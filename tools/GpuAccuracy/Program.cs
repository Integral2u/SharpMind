using System.Diagnostics;
using System.Text.Json;
using SharpMind.Core;
using SharpMind.Core.Quantization;
using SharpMind.Core.Tensors;
using SharpMind.GPU;
using SharpMind.Model;
using SharpMind.Model.Config;
using SharpMind.Model.Format;
using SharpMind.Tokenization;

// GPU vs CPU accuracy probe for real GGUFs.
//
//   gpu-accuracy device
//   gpu-accuracy cpu <model.gguf> <prompt> <decodeTokens> <ref.bin>
//   gpu-accuracy gpu <model.gguf> <ref.bin> <report.json>
//
// CPU and GPU run in separate processes: the transformer keeps cached state and
// the GPU engine can hold device copies, so one process per backend is the only
// unambiguous comparison.

string mode = args.Length > 0 ? args[0] : "device";
return mode switch
{
    "device" => Device(),
    "dtypes" => Dtypes(args),
    "cpu" => Cpu(args),
    "gpu" => Gpu(args),
    _ => Usage(),
};

static int Usage()
{
    Console.Error.WriteLine("usage: gpu-accuracy device | cpu <model> <prompt> <decode> <ref> | gpu <model> <ref> <report>");
    return 2;
}

static int Dtypes(string[] args)
{
    if (args.Length < 2) return Usage();
    var meta = GgufLoader.LoadMeta(Path.GetFullPath(args[1]));
    foreach (var tensor in meta.Tensors.Where(t => t.Name.Contains("token_embd") || t.Name.Contains("output")))
        Console.WriteLine($"io {tensor.Dtype,-6} {tensor.Name} [{string.Join(",", tensor.Shape)}]");
    foreach (var group in meta.Tensors.GroupBy(t => t.Dtype).OrderBy(g => g.Key))
    {
        Console.WriteLine($"{group.Key,-6} {group.Count(),4} tensors");
        foreach (var tensor in group.OrderBy(t => t.Name).Take(12))
            Console.WriteLine($"  {tensor.Name} [{string.Join(",", tensor.Shape)}]");
        if (group.Count() > 12) Console.WriteLine($"  ... {group.Count() - 12} more");
    }
    return 0;
}

static int Device()
{
    Console.WriteLine($"host-dtype-env: {Environment.GetEnvironmentVariable("SHARPMIND_GPU_HOST_DTYPE") ?? "<null>"}");
    Console.WriteLine($"backend-hint: {GpuDevice.BackendHint() ?? "<none>"}");
    GpuDevice? device = GpuDevice.TryCreate(out string? reason);
    if (device is null)
    {
        Console.WriteLine($"device-unavailable: {reason}");
        return 3;
    }

    using (device)
    {
        Console.WriteLine($"description: {device.Description}");
        Console.WriteLine($"cuda-cublas: {device.HasCublas}");
        Console.WriteLine($"cpu-fallback: {device.IsCpuFallback}");
        Console.WriteLine($"tf32: {device.UseTf32}");
        return device.IsCpuFallback ? 4 : 0;
    }
}

static int Cpu(string[] args)
{
    if (args.Length < 5)
        return Usage();

    string modelPath = Path.GetFullPath(args[1]);
    string prompt = args[2];
    if (prompt.Length > 1 && prompt[0] == '@' && File.Exists(prompt[1..]))
        prompt = File.ReadAllText(prompt[1..]);
    int decodeTokens = int.Parse(args[3]);
    string refPath = Path.GetFullPath(args[4]);

    // The production CPU path repacks quantized weights to int8 activations
    // (approximate). The accuracy reference must be the exact float x quant
    // kernel, which is what the GPU dequant path reproduces.
    if (Environment.GetEnvironmentVariable("SHARPMIND_ACC_EXACT") != "0")
    {
        Q8_0WideWeights.Enabled = false;
        Q4KWideWeights.Enabled = false;
        Q6KWideWeights.Enabled = false;
        WideByteWeights.Enabled = false;
    }
    using Loaded loaded = LoadedModel(modelPath);
    int[] promptIds = loaded.Tokenizer.Encode(prompt, addBos: true, addEos: false);
    int vocab = loaded.Model.Config.VocabSize;
    int maxSeq = promptIds.Length + decodeTokens + 16;

    IKVCache[] caches = CreateCaches(loaded.Config, maxSeq);
    try
    {
        var watch = Stopwatch.StartNew();
        var ids = new Tensor<int>(1, promptIds.Length);
        promptIds.CopyTo(ids.Data);
        int token;
        float[] first;
        using (Tensor<float> logits = loaded.Model.ForwardLastLogits(ids, caches, 0))
        {
            ids.Dispose();
            first = SliceLogits(logits.Data, vocab);
            token = ArgMax(first);
        }
        double prefillSeconds = watch.Elapsed.TotalSeconds;

        var steps = new List<(int Token, float[] Logits)> { (token, first) };
        int position = promptIds.Length;
        watch.Restart();
        for (int i = 1; i < decodeTokens; i++)
        {
            var input = new Tensor<int>(1, 1);
            input.Data[0] = token;
            using (Tensor<float> logits = loaded.Model.ForwardLastLogits(input, caches, position++))
            {
                input.Dispose();
                float[] values = SliceLogits(logits.Data, vocab);
                token = ArgMax(values);
                steps.Add((token, values));
            }
        }
        double decodeSeconds = watch.Elapsed.TotalSeconds;

        var tokens = steps.Select(s => s.Token).ToArray();
        using (var writer = new BinaryWriter(File.Create(refPath)))
        {
            writer.Write("SMGA1");
            writer.Write(1);
            writer.Write(promptIds.Length);
            foreach (int id in promptIds) writer.Write(id);
            writer.Write(steps.Count);
            writer.Write(vocab);
            foreach ((int tokenId, float[] logits) in steps)
            {
                writer.Write(tokenId);
                foreach (float value in logits) writer.Write(value);
            }
        }

        Console.WriteLine($"cpu model={Path.GetFileName(modelPath)} vocab={vocab} prompt={promptIds.Length} steps={steps.Count} " +
                          $"prefill={prefillSeconds:F2}s decode={decodeSeconds:F2}s");
        Console.WriteLine($"cpu tokens: {string.Join(',', tokens)}");
        Console.WriteLine($"cpu text: {loaded.Tokenizer.Decode(tokens)}");
        return 0;
    }
    finally
    {
        foreach (IKVCache cache in caches)
            if (cache is IDisposable disposable) disposable.Dispose();
    }
}

static int Gpu(string[] args)
{
    if (args.Length < 4)
        return Usage();

    string modelPath = Path.GetFullPath(args[1]);
    string refPath = Path.GetFullPath(args[2]);
    string reportPath = Path.GetFullPath(args[3]);

    var reference = ReadReference(refPath);
    using Loaded loaded = LoadedModel(modelPath);
    if (loaded.Model.Config.VocabSize != reference.Vocab)
        throw new InvalidDataException($"vocab mismatch: model {loaded.Model.Config.VocabSize}, reference {reference.Vocab}");

    using GpuDevice? device = GpuDevice.TryCreate(out string? reason);
    if (device is null)
    {
        Console.Error.WriteLine($"GPU unavailable: {reason}");
        return 3;
    }
    if (device.IsCpuFallback)
    {
        Console.Error.WriteLine("GPU unavailable: ILGPU fell back to its CPU accelerator");
        return 4;
    }

    int maxSeq = Math.Max(256, reference.PromptIds.Length + reference.Steps.Count + 16);
    using var engine = new GpuInferenceEngine(
        device, loaded.Model, loaded.Sharp,
        maxCacheLength: maxSeq,
        maxPromptTokens: Math.Min(maxSeq, 1024));

    var watch = Stopwatch.StartNew();
    ReadOnlyMemory<float> logits = engine.Prefill(reference.PromptIds);
    double prefillSeconds = watch.Elapsed.TotalSeconds;
    float[] first = SliceLogits(logits.Span, reference.Vocab);
    int token = ArgMax(first);

    var gpuSteps = new List<(int Token, float[] Logits)> { (token, first) };
    watch.Restart();
    for (int i = 1; i < reference.Steps.Count; i++)
    {
        logits = engine.DecodeStep(token);
        float[] values = SliceLogits(logits.Span, reference.Vocab);
        token = ArgMax(values);
        gpuSteps.Add((token, values));
    }
    double decodeSeconds = watch.Elapsed.TotalSeconds;

    var stepReports = new List<object>();
    double worstAbs = 0, worstRel = 0, worstCos = 1;
    int top1Matches = 0, firstDivergence = -1;
    bool finite = true, nonZero = true, step0Top = false;
    for (int i = 0; i < reference.Steps.Count; i++)
    {
        float[] expected = reference.Steps[i].Logits;
        float[] actual = gpuSteps[i].Logits;
        double maxAbs = 0, maxRef = 0, dot = 0, normA = 0, normB = 0;
        for (int j = 0; j < expected.Length; j++)
        {
            float e = expected[j], a = actual[j];
            if (!float.IsFinite(e) || !float.IsFinite(a)) finite = false;
            double diff = Math.Abs((double)e - a);
            if (diff > maxAbs) maxAbs = diff;
            double absRef = Math.Abs((double)e);
            if (absRef > maxRef) maxRef = absRef;
            dot += (double)e * a;
            normA += (double)e * e;
            normB += (double)a * a;
        }
        double rel = maxAbs / Math.Max(maxRef, 1e-12);
        double cos = dot / Math.Max(Math.Sqrt(normA) * Math.Sqrt(normB), 1e-30);
        if (maxAbs > worstAbs) worstAbs = maxAbs;
        if (rel > worstRel) worstRel = rel;
        if (cos < worstCos) worstCos = cos;
        if (maxRef == 0 && maxAbs == 0) nonZero = false;

        int expectedTop = ArgMax(expected);
        int actualTop = ArgMax(actual);
        bool topMatch = expectedTop == actualTop;
        bool tokenMatch = reference.Steps[i].Token == gpuSteps[i].Token;
        if (i == 0) step0Top = topMatch;
        if (topMatch) top1Matches++;
        if (!tokenMatch && firstDivergence < 0) firstDivergence = i;

        stepReports.Add(new
        {
            step = i,
            cpuToken = reference.Steps[i].Token,
            gpuToken = gpuSteps[i].Token,
            cpuTop = expectedTop,
            gpuTop = actualTop,
            topMatch,
            tokenMatch,
            maxAbs = Math.Round(maxAbs, 6),
            maxRel = Math.Round(rel, 8),
            cosine = Math.Round(cos, 8),
        });
    }

    bool pass = finite && nonZero && step0Top && top1Matches >= reference.Steps.Count - 1 && worstCos >= 0.999;
    var report = new
    {
        model = Path.GetFileName(modelPath),
        device = device.Description,
        cublas = device.HasCublas,
        tf32 = device.UseTf32,
        cpuFallback = GpuInferenceEngine.DescribeCpuFallback(loaded.Meta, loaded.Config, loaded.Sharp),
        promptTokens = reference.PromptIds.Length,
        decodeSteps = reference.Steps.Count,
        vocab = reference.Vocab,
        prefillSeconds = Math.Round(prefillSeconds, 3),
        decodeSeconds = Math.Round(decodeSeconds, 3),
        cpuTokens = reference.Steps.Select(s => s.Token).ToArray(),
        gpuTokens = gpuSteps.Select(s => s.Token).ToArray(),
        top1Matches,
        firstDivergence,
        maxAbs = Math.Round(worstAbs, 6),
        maxRel = Math.Round(worstRel, 8),
        minCosine = Math.Round(worstCos, 8),
        finite,
        nonZero,
        pass,
        steps = stepReports,
    };

    string reportJson = JsonSerializer.Serialize(report, new JsonSerializerOptions { WriteIndented = true });
    File.WriteAllText(reportPath, reportJson);
    WriteReference(reportPath + ".bin", reference.PromptIds, gpuSteps, reference.Vocab);
    Console.WriteLine(reportJson);
    return pass ? 0 : 5;
}

static Loaded LoadedModel(string modelPath)
{
    var helper = ModelFormatHelpers.GetModelMetaHelperFor(ModelFormat.Gguf);
    helper.Load(modelPath, null, out ModelMetaData meta, out ModelConfig config, out Tokenizer? tokenizer);
    if (tokenizer is null) throw new InvalidOperationException($"no tokenizer in {modelPath}");

    SharpMindConfig sharp = config.ForModel();
    Dictionary<string, string> mapping = sharp.ToJigSawMapping();
    bool resident = Environment.GetEnvironmentVariable("SHARPMIND_ACC_RESIDENT") != "0";
    TransformerWeights weights = ModelFactory.CreateWeights(
        config, sharp, QuantizationFactory.Create(mapping), modelPath,
        LoadMode.Full, quantizedResident: resident, maxParallelLoadDegree: 1);
    weights.InitializeWeights();
    Transformer model = ModelFactory.CreateTransformer(weights, sharp, mapping);
    return new Loaded(weights, model, tokenizer, config, sharp, meta);
}

static IKVCache[] CreateCaches(ModelConfig config, int maxSeq)
{
    var builder = new KVCacherBuilder();
    var caches = new IKVCache[config.NumLayers];
    for (int layer = 0; layer < config.NumLayers; layer++)
    {
        caches[layer] = config.IsShortConvLayer(layer)
            ? new ShortConvCache(config.ShortConvCacheLength - 1, config.HiddenDim, 1, maxSeq)
            : config.IsRecurrentLayer(layer)
                ? new DeltaNetCache(config.SsmConvKernel, config.SsmConvDim, config.SsmTimeStepRank,
                    config.SsmStateSize, config.SsmValueHeadDim, 1, maxSeq)
                : builder.CreateKVCache(1, config.NumKvHeads, maxSeq, config.HeadDimForLayer(layer));
    }
    return caches;
}

static float[] SliceLogits(ReadOnlySpan<float> data, int vocab) =>
    data[^vocab..].ToArray();

static int ArgMax(ReadOnlySpan<float> values)
{
    int best = 0;
    float bestValue = values[0];
    for (int i = 1; i < values.Length; i++)
    {
        if (values[i] > bestValue)
        {
            bestValue = values[i];
            best = i;
        }
    }
    return best;
}

static void WriteReference(string path, int[] prompt, List<(int Token, float[] Logits)> steps, int vocab)
{
    using var writer = new BinaryWriter(File.Create(path));
    writer.Write("SMGA1");
    writer.Write(1);
    writer.Write(prompt.Length);
    foreach (int id in prompt) writer.Write(id);
    writer.Write(steps.Count);
    writer.Write(vocab);
    foreach ((int token, float[] logits) in steps)
    {
        writer.Write(token);
        foreach (float value in logits) writer.Write(value);
    }
}

static Reference ReadReference(string path)
{
    using var reader = new BinaryReader(File.OpenRead(path));
    string magic = reader.ReadString();
    if (magic != "SMGA1") throw new InvalidDataException($"bad reference magic: {magic}");
    int version = reader.ReadInt32();
    if (version != 1) throw new InvalidDataException($"unsupported reference version {version}");
    int promptLength = reader.ReadInt32();
    var prompt = new int[promptLength];
    for (int i = 0; i < promptLength; i++) prompt[i] = reader.ReadInt32();
    int steps = reader.ReadInt32();
    int vocab = reader.ReadInt32();
    var values = new List<(int Token, float[] Logits)>(steps);
    for (int i = 0; i < steps; i++)
    {
        int token = reader.ReadInt32();
        var logits = new float[vocab];
        for (int j = 0; j < vocab; j++) logits[j] = reader.ReadSingle();
        values.Add((token, logits));
    }
    return new Reference(prompt, values, vocab);
}

internal sealed record Reference(int[] PromptIds, List<(int Token, float[] Logits)> Steps, int Vocab);

internal sealed class Loaded : IDisposable
{
    private readonly TransformerWeights _weights;

    public Loaded(TransformerWeights weights, Transformer model, Tokenizer tokenizer,
        ModelConfig config, SharpMindConfig sharp, ModelMetaData meta)
    {
        _weights = weights;
        Model = model;
        Tokenizer = tokenizer;
        Config = config;
        Sharp = sharp;
        Meta = meta;
    }

    public Transformer Model { get; }
    public Tokenizer Tokenizer { get; }
    public ModelConfig Config { get; }
    public SharpMindConfig Sharp { get; }
    public ModelMetaData Meta { get; }

    public void Dispose()
    {
        Model.Dispose();
        _weights.Dispose();
    }
}
