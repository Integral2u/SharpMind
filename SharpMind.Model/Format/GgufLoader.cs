using SharpMind.Core;
using SharpMind.Core.Diagnostics;
using SharpMind.Core.Quantization;
using SharpMind.Model.Config;
using SharpMind.Tokenization;
using System.IO.MemoryMappedFiles;
using System.Text.RegularExpressions;

namespace SharpMind.Model.Format;

/// <summary>
/// Loads GGUF containers. The GGUF-specific work lives here: reading the binary
/// header/KV/tensor index (<see cref="LoadMeta"/>), deriving config and tokenizer
/// from it, and the row-aligned on-disk byte rule inherited from
/// <see cref="ModelLoaderBase.RawByteCount"/>. Everything after the index —
/// target resolution, raw-quantized-data handling, fused QKV/expert slicing,
/// dequantization — is shared with <see cref="SmmLoader"/> in
/// <see cref="ModelLoaderBase"/>.
/// </summary>
public sealed class GgufLoader(QuantizationOps qOps, string path, ModelConfig config, bool useSafeIo = false,
    int maxParallelLoadDegree = 0) : ModelLoaderBase(qOps, path, config, useSafeIo, maxParallelLoadDegree)
{
    private const uint Magic = 0x46554747;

    protected override ModelMetaData LoadIndex() => LoadMeta(_path);

    protected override bool RawRowsArePadded => true;

    private static object ReadValue(BinaryReader reader, uint valType) => valType switch
    {
        0 => reader.ReadByte(),
        1 => reader.ReadSByte(),
        2 => reader.ReadUInt16(),
        3 => reader.ReadInt16(),
        4 => reader.ReadUInt32(),
        5 => reader.ReadInt32(),
        6 => reader.ReadSingle(),
        7 => reader.ReadBoolean(),
        10 => reader.ReadUInt64(),
        11 => reader.ReadInt64(),
        12 => reader.ReadDouble(),
        _ => throw new InvalidDataException("Unknown scalar type: " + valType)
    };

    private static (ulong len, string str) ReadString(BinaryReader reader)
    {
        var len = reader.ReadUInt64();
        var bytes = ReadBytes(reader, len, "string");
        return (len, System.Text.Encoding.UTF8.GetString(bytes));
    }

    private static string ReadStringValue(BinaryReader reader)
    {
        var len = reader.ReadUInt64();
        var bytes = ReadBytes(reader, len, "string value");
        return System.Text.Encoding.UTF8.GetString(bytes);
    }

    private static byte[] ReadBytes(BinaryReader reader, ulong length, string description)
    {
        if (length > int.MaxValue)
            throw new InvalidDataException($"GGUF {description} length {length} exceeds supported limits.");

        long remaining = reader.BaseStream.Length - reader.BaseStream.Position;
        if ((long)length > remaining)
            throw new InvalidDataException($"GGUF {description} length {length} exceeds the remaining file data.");

        var bytes = reader.ReadBytes((int)length);
        if ((ulong)bytes.Length != length)
            throw new EndOfStreamException($"Unexpected end of file while reading GGUF {description}.");
        return bytes;
    }

    private static object? ReadArrayValue(BinaryReader reader)
    {
        var elemType = reader.ReadUInt32();
        var arrLen = reader.ReadUInt64();
        if (arrLen > int.MaxValue)
            throw new InvalidDataException($"GGUF array length {arrLen} exceeds supported limits.");
        int len = (int)arrLen;

        switch (elemType)
        {
            case 8: // String
                {
                    var arr = new string[len];
                    for (int i = 0; i < len; i++)
                        arr[i] = ReadStringValue(reader);
                    return arr;
                }
            case 6: // Float32
                {
                    var arr = new float[len];
                    for (int i = 0; i < len; i++)
                        arr[i] = reader.ReadSingle();
                    return arr;
                }
            case 5: // Int32
                {
                    var arr = new int[len];
                    for (int i = 0; i < len; i++)
                        arr[i] = reader.ReadInt32();
                    return arr;
                }
            case 7: // Bool
                {
                    var arr = new bool[len];
                    for (int i = 0; i < len; i++)
                        arr[i] = reader.ReadBoolean();
                    return arr;
                }
            case 4: // UInt32
                {
                    var arr = new uint[len];
                    for (int i = 0; i < len; i++)
                        arr[i] = reader.ReadUInt32();
                    return arr;
                }
            case 11: // Int64
                {
                    var arr = new long[len];
                    for (int i = 0; i < len; i++)
                        arr[i] = reader.ReadInt64();
                    return arr;
                }
            default:
                {
                    int elemSize = elemType switch
                    {
                        0 => 1,
                        1 => 1,
                        2 => 2,
                        3 => 2,
                        7 => 1,
                        10 => 8,
                        12 => 8,
                        _ => 4
                    };
                    long byteCount;
                    try
                    {
                        byteCount = checked((long)len * elemSize);
                    }
                    catch (OverflowException ex)
                    {
                        throw new InvalidDataException("GGUF array byte count overflows a signed 64-bit value.", ex);
                    }
                    if (byteCount > reader.BaseStream.Length - reader.BaseStream.Position)
                        throw new InvalidDataException("GGUF array exceeds the remaining file data.");
                    reader.BaseStream.Position += byteCount;
                    return null;
                }
        }
    }

    // ── Static helpers (metadata / config / tokenizer loading) ────────────

    public static string[]? GetStringArray(ModelMetaData meta, string key)
        => meta.KvPairs.FirstOrDefault(p => p.Key == key).Value as string[];

    public static int[]? GetIntArray(ModelMetaData meta, string key)
        => meta.KvPairs.FirstOrDefault(p => p.Key == key).Value as int[];

    /// <summary>
    /// Reads an integer-array metadata key, accepting both GGUF INT32 arrays
    /// (etype 5) and UINT32 arrays (etype 4). Returns null when absent, empty,
    /// of an unexpected type, or containing values outside the int range.
    /// </summary>
    public static int[]? GetIntArrayNormalized(ModelMetaData meta, string key)
    {
        var value = meta.KvPairs.FirstOrDefault(p => p.Key == key).Value;
        if (value is int[] ia) return ia.Length == 0 ? null : ia;
        if (value is uint[] ua)
        {
            var result = new int[ua.Length];
            for (int i = 0; i < ua.Length; i++)
            {
                if (ua[i] > int.MaxValue) return null;
                result[i] = (int)ua[i];
            }
            return result.Length == 0 ? null : result;
        }
        return null;
    }

    public static float[]? GetFloatArray(ModelMetaData meta, string key)
        => meta.KvPairs.FirstOrDefault(p => p.Key == key).Value as float[];

    public static bool[]? GetBoolArray(ModelMetaData meta, string key)
        => meta.KvPairs.FirstOrDefault(p => p.Key == key).Value as bool[];

    public static ModelMetaData LoadMeta(string path)
    {
        using var stream = ModelFileIo.OpenRead(path);
        using var reader = new BinaryReader(stream);

        var meta = new ModelMetaData();

        uint magic = reader.ReadUInt32();
        if (magic != Magic) throw new InvalidDataException("Not GGUF: " + magic.ToString("X8"));

        meta.Version = reader.ReadUInt32();
        meta.TensorCount = reader.ReadInt64();
        meta.KvCount = reader.ReadInt64();

        for (int i = 0; i < meta.KvCount; i++)
        {
            var (keyLen, key) = ReadString(reader);
            uint valType = reader.ReadUInt32();
            object? val = valType switch
            {
                8 => ReadStringValue(reader),
                9 => ReadArrayValue(reader),
                _ => ReadValue(reader, valType),
            };
            if (val != null)
                meta.KvPairs.Add(new KvPair { Key = key, Value = val });
        }

        for (int i = 0; i < meta.TensorCount; i++)
        {
            try
            {
                var (nameLen, name) = ReadString(reader);
                if (nameLen == 0 || nameLen > 500) break;

                var nDims = reader.ReadUInt32();
                if (nDims > 10) break;

                var shape = new int[nDims];
                for (int j = 0; j < nDims; j++) shape[j] = (int)reader.ReadUInt64();

                var dtype = GgufTypeMap.FromGgufId(reader.ReadUInt32(), name);
                var offset = reader.ReadUInt64();

                meta.Tensors.Add(new TensorInfo { Name = name, Dtype = dtype, Shape = shape, Offset = (long)offset });
            }
            catch (NotSupportedException) { throw; }
            catch (Exception ex) { SanityChecks.WriteLine($"GgufLoader: tensor metadata read failed: {ex.Message}"); break; }
        }

        uint alignment = (uint)meta.GetLong("general.alignment", 32);
        long pos = stream.Position;
        meta.DataOffset = (pos + alignment - 1) & ~(alignment - 1);

        return meta;
    }

    public static ModelConfig? LoadConfig(ModelMetaData meta)
    {
        string arch = meta.GetString("general.architecture");
        if (string.IsNullOrWhiteSpace(arch)) return null;

        if (arch.Equals("asr", StringComparison.OrdinalIgnoreCase))
            throw new NotSupportedException(
                "This file is a Nemotron ASR speech model (general.architecture='asr'). " +
                "Load it with SharpMind.Model.Asr.NemotronAsrRuntime; the decoder-only text loader does not apply.");
        if (arch.Equals("clip", StringComparison.OrdinalIgnoreCase))
            throw new NotSupportedException(
                "This file is a multimodal projector (mmproj), not a chat model. " +
                "Select the backbone GGUF instead and pair the projector with it.");

        int vocabSize = 32000, hiddenDim = 1536, numLayers = 28;
        int numHeads = 12, numKvHeads = 12, ffnDim = 6144, maxSeqLen = 2048;

        var embdInfo = meta.Tensors.FirstOrDefault(
            t => t.Name.Contains("token_embd") && t.Name.Contains("weight"));

        if (embdInfo.Shape is { Length: >= 2 })
        {
            long d0 = embdInfo.Shape[0], d1 = embdInfo.Shape[1];
            if (d0 > d1) { vocabSize = (int)d0; hiddenDim = (int)d1; }
            else { vocabSize = (int)d1; hiddenDim = (int)d0; }
        }

        hiddenDim = (int)meta.GetLong($"{arch}.embedding_length", hiddenDim);
        ffnDim = (int)meta.GetLong($"{arch}.feed_forward_length", ffnDim);
        maxSeqLen = (int)meta.GetLong($"{arch}.context_length", maxSeqLen);
        numHeads = (int)meta.GetLong($"{arch}.attention.head_count", numHeads);
        numKvHeads = (int)meta.GetLong($"{arch}.attention.head_count_kv", -1);
        if (numKvHeads <= 0) numKvHeads = numHeads;

        // Per-layer KV head counts ({arch}.attention.head_count_kv as an array).
        // Zero entries mark blocks without attention (e.g. LFM2 short-conv layers).
        // NumKvHeads is set to the maximum across all attention blocks.
        int[]? layerKvHeads = GetIntArrayNormalized(meta, $"{arch}.attention.head_count_kv");
        if (layerKvHeads is { Length: > 0 })
        {
            int maxLayerKvHeads = layerKvHeads.Max();
            if (maxLayerKvHeads > 0)
            {
                numKvHeads = maxLayerKvHeads;
            }
            else
            {
                // All zeros — treat the key as absent and keep the scalar path.
                layerKvHeads = null;
            }
        }

        long rawKeyLen = meta.GetLong($"{arch}.attention.key_length", -1);
        int? keyLength = rawKeyLen > 0 ? (int)rawKeyLen : null;
        long rawValLen = meta.GetLong($"{arch}.attention.value_length", -1);
        int? valueLength = rawValLen > 0 ? (int)rawValLen : null;

        numLayers = (int)meta.GetLong($"{arch}.block_count", numLayers);

        // MTP draft blocks sit at the end of the stack and are counted by
        // block_count, but llama.cpp runs only block_count - nextn in the main
        // pass (llama_hparams::n_layer() = n_layer_all - n_layer_nextn). Keeping
        // them in NumLayers ran an extra layer and mismatched every logit.
        int nextnPredictLayers = (int)meta.GetLong($"{arch}.nextn_predict_layers", 0);
        if (nextnPredictLayers < 0 || nextnPredictLayers >= numLayers)
        {
            if (nextnPredictLayers != 0)
                throw new InvalidDataException(
                    $"'{arch}.nextn_predict_layers' is {nextnPredictLayers}, which leaves no trunk layers " +
                    $"out of block_count {numLayers}.");
            nextnPredictLayers = 0;
        }
        numLayers -= nextnPredictLayers;

        // Looped transformers start with block_count as the execution-slot
        // count. Ouro/Nanbeige repeat their whole physical stack via num_loops;
        // SenseNova-Loop repeats only [loop.start, loop.end) loop.count times
        // and names post-loop tensors by their execution slot, so recover the
        // distinct physical layer count from the metadata before loading.
        bool isSensenovaLoop = arch.Equals("sensenova_loop", StringComparison.OrdinalIgnoreCase);
        bool loopedArch = arch.Equals("ouro", StringComparison.OrdinalIgnoreCase) ||
                          arch.Equals("nanbeige", StringComparison.OrdinalIgnoreCase) ||
                          isSensenovaLoop;
        int numLoops = 1;
        int loopStart = 0;
        int loopEnd = -1;
        bool skipLoopFinalNorm = false;
        if (isSensenovaLoop)
        {
            long rawLoopStart = meta.GetLong($"{arch}.loop.start", -1);
            long rawLoopEnd = meta.GetLong($"{arch}.loop.end", -1);
            long rawLoopCount = meta.GetLong($"{arch}.loop.count", -1);
            if (rawLoopStart < 0 || rawLoopEnd <= rawLoopStart || rawLoopCount < 1 ||
                rawLoopStart > int.MaxValue || rawLoopEnd > int.MaxValue || rawLoopCount > int.MaxValue)
                throw new InvalidDataException(
                    $"'{arch}' loop settings are invalid (start={rawLoopStart}, end={rawLoopEnd}, count={rawLoopCount}).");
            int start = (int)rawLoopStart;
            int end = (int)rawLoopEnd;
            int count = (int)rawLoopCount;
            long loopedSlots = start + (long)(end - start) * count;
            if (end > numLayers || loopedSlots > numLayers)
                throw new InvalidDataException(
                    $"'{arch}' loop range [{start}, {end}) x {count} exceeds the {numLayers} trunk block slots.");
            int postCount = (int)(numLayers - loopedSlots);
            numLayers = checked(end + postCount);
            loopStart = start;
            loopEnd = end;
            numLoops = count;
            // SenseNova-Loop applies the shared final norm once after every
            // execution; only its loop interval repeats, without extra norms.
            skipLoopFinalNorm = true;
            // The release GGUF carries an optional MTP draft block in the slot
            // after the post-loop layers. Looped MTP is unsupported in 1.1.4,
            // so ignore that draft block and load the 56-execution trunk.
            nextnPredictLayers = 0;
        }
        else
        {
            long rawNumLoops = meta.GetLong($"{arch}.num_loops", 1);
            if (rawNumLoops < 1 || rawNumLoops > int.MaxValue)
                throw new InvalidDataException($"'{arch}.num_loops' must be a positive 32-bit integer (was {rawNumLoops}).");
            if (rawNumLoops > 1 && !loopedArch)
                throw new NotSupportedException(
                    $"'{arch}.num_loops' = {rawNumLoops} is a looped transformer, but architecture '{arch}' " +
                    "is not supported by SharpMind's loop unrolling (supported: ouro, nanbeige, sensenova_loop).");
            numLoops = (int)rawNumLoops;
            skipLoopFinalNorm = loopedArch &&
                meta.GetLong($"{arch}.skip_loop_final_norm", 0) != 0;
        }

        float ropeTheta = meta.GetFloat($"{arch}.rope.freq_base",
                          meta.GetFloat("rope_theta",
                          meta.GetFloat("rope.freq_base", 10_000f)));

        float ropeThetaSwa = meta.GetFloat($"{arch}.rope.freq_base_swa", float.NaN);
        float? ropeThetaSwaValue = float.IsNaN(ropeThetaSwa) ? null : ropeThetaSwa;

        int tensorVocabSize = vocabSize; // from token_embd.weight shape
        int metaVocab = (int)meta.GetLong($"{arch}.vocab_size",
                         meta.GetLong("tokenizer.ggml.token_count",
                         meta.GetLong("vocab_size", vocabSize)));
        // Clamp to tensor dimension — metadata token count may include
        // added-token entries that the GGUF embedding tensor doesn't store.
        if (metaVocab > 0) vocabSize = Math.Min(metaVocab, tensorVocabSize);

        long rawHeadDim = meta.GetLong($"{arch}.head_dim", -1);
        int? headDimOverride = rawHeadDim > 0 ? (int)rawHeadDim : null;

        long rawRopeDim = meta.GetLong($"{arch}.rope.dimension_count", -1);
        int? ropeDim = rawRopeDim > 0 ? (int)rawRopeDim : null;
        // llama.cpp defaults n_rot to the key length (full rotary) when the
        // GGUF omits rope.dimension_count — Gemma-3 rotates the full 256-dim
        // head, not headDim/2. Only an explicit key narrows the rotary span.

        // Gemma 3n/4 per-layer geometry. Full-attention and sliding-window layers
        // use different head dims and rotary spans; trailing layers share the KV
        // cache of earlier ones; each layer consumes a per-layer token embedding.
        long rawKeyLenSwa = meta.GetLong($"{arch}.attention.key_length_swa", -1);
        int? keyLengthSwa = rawKeyLenSwa > 0 ? (int)rawKeyLenSwa : null;
        long rawValLenSwa = meta.GetLong($"{arch}.attention.value_length_swa", -1);
        int? valueLengthSwa = rawValLenSwa > 0 ? (int)rawValLenSwa : null;
        long rawRopeDimSwa = meta.GetLong($"{arch}.rope.dimension_count_swa", -1);
        int? ropeDimSwa = rawRopeDimSwa > 0 ? (int)rawRopeDimSwa : null;
        long rawPerLayer = meta.GetLong($"{arch}.embedding_length_per_layer_input", -1);
        int perLayerEmbdDim = rawPerLayer > 0 ? (int)rawPerLayer : 0;
        long rawSharedKv = meta.GetLong($"{arch}.attention.shared_kv_layers", -1);
        int sharedKvLayers = rawSharedKv > 0 ? (int)rawSharedKv : 0;
        float rawSoftcap = meta.GetFloat($"{arch}.final_logit_softcapping", float.NaN);
        float finalLogitSoftcap = float.IsNaN(rawSoftcap) ? 0f : rawSoftcap;
        // Gemma 4 scales attention logits by 1.0 (self.scaling = 1.0), not 1/sqrt(head_dim).
        float? attentionScale = arch.StartsWith("gemma4", StringComparison.OrdinalIgnoreCase) ? 1.0f : null;

        // Qwen3.5 hybrid Gated DeltaNet (linear-attention) layers. The metadata
        // names come straight from llama.cpp's qwen35 loader; SenseNova-Loop is
        // a Qwen3.5-compatible hybrid with an additional looped mHC interval.
        bool isQwen35 = arch.StartsWith("qwen35", StringComparison.OrdinalIgnoreCase) || isSensenovaLoop;
        long rawSsmConv = meta.GetLong($"{arch}.ssm.conv_kernel", -1);
        int ssmConvKernel = rawSsmConv > 0 ? (int)rawSsmConv : 0;
        long rawSsmInner = meta.GetLong($"{arch}.ssm.inner_size", -1);
        int ssmInnerSize = rawSsmInner > 0 ? (int)rawSsmInner : 0;
        long rawSsmState = meta.GetLong($"{arch}.ssm.state_size", -1);
        int ssmStateSize = rawSsmState > 0 ? (int)rawSsmState : 0;
        long rawSsmRank = meta.GetLong($"{arch}.ssm.time_step_rank", -1);
        int ssmTimeStepRank = rawSsmRank > 0 ? (int)rawSsmRank : 0;
        long rawSsmGroups = meta.GetLong($"{arch}.ssm.group_count", -1);
        int ssmGroupCount = rawSsmGroups > 0 ? (int)rawSsmGroups : 0;
        long rawFullAttentionInterval = meta.GetLong($"{arch}.full_attention_interval", -1);
        int? fullAttentionInterval = rawFullAttentionInterval > 0
            ? (int)rawFullAttentionInterval
            : ssmInnerSize > 0 ? 4 : null;

        // SenseNova-Loop's two/four-stream mHC residual routing inside the
        // looped block. Only metadata-driven; no other architecture uses it.
        int mhcStart = -1;
        int mhcEnd = -1;
        int mhcStreams = 0;
        int mhcIterations = 20;
        bool mhcFixedIdentity = false;
        float mhcPreScale = 1f;
        if (isSensenovaLoop)
        {
            long rawMhcStreams = meta.GetLong($"{arch}.mhc.streams", 0);
            if (rawMhcStreams > 0)
            {
                long rawMhcStart = meta.GetLong($"{arch}.mhc.start", -1);
                long rawMhcEnd = meta.GetLong($"{arch}.mhc.end", -1);
                long rawMhcIterations = meta.GetLong($"{arch}.mhc.iterations", 20);
                long rawMhcFixed = meta.GetLong($"{arch}.mhc.fixed_identity", 0);
                float rawMhcPreScale = meta.GetFloat($"{arch}.mhc.pre_scale", 1f);
                if (rawMhcStreams is not (2 or 4) ||
                    rawMhcStart < 0 || rawMhcEnd <= rawMhcStart || rawMhcEnd > numLayers ||
                    rawMhcIterations < 1 || rawMhcIterations > int.MaxValue ||
                    !float.IsFinite(rawMhcPreScale) || rawMhcPreScale <= 0f)
                    throw new InvalidDataException(
                        $"'{arch}' mHC settings are invalid (start={rawMhcStart}, end={rawMhcEnd}, " +
                        $"streams={rawMhcStreams}, iterations={rawMhcIterations}, pre_scale={rawMhcPreScale}).");
                mhcStart = (int)rawMhcStart;
                mhcEnd = (int)rawMhcEnd;
                mhcStreams = (int)rawMhcStreams;
                mhcIterations = (int)rawMhcIterations;
                mhcFixedIdentity = rawMhcFixed != 0;
                mhcPreScale = rawMhcPreScale;
            }
        }

        // GetString returns "" for an absent key; keep the config null so the SMM->GGUF
        // converter omits the key (llama.cpp treats an empty scaling type as an error).
        string? ropeScalingType = meta.GetString($"{arch}.rope.scaling.type") is { Length: > 0 } rst ? rst : null;
        float ropeFactor = meta.GetFloat($"{arch}.rope.scaling.factor", float.NaN);
        float? ropeScalingFactor = float.IsNaN(ropeFactor) ? null : ropeFactor;
        long rawRopeOrigCtx = meta.GetLong($"{arch}.rope.scaling.original_context_length", -1);
        int? ropeOriginalContextLength = rawRopeOrigCtx > 0 ? (int)rawRopeOrigCtx : null;

        float lowFreq = meta.GetFloat($"{arch}.rope.scaling.low_freq_factor", float.NaN);
        float? ropeLowFreqFactor = float.IsNaN(lowFreq) ? null : lowFreq;
        float highFreq = meta.GetFloat($"{arch}.rope.scaling.high_freq_factor", float.NaN);
        float? ropeHighFreqFactor = float.IsNaN(highFreq) ? null : highFreq;

        float yarnLogMul = meta.GetFloat($"{arch}.rope.scaling.yarn_log_multiplier", float.NaN);
        float? ropeYarnLogMultiplier = float.IsNaN(yarnLogMul) ? null : yarnLogMul;

        // MLA: one compressed KV latent per token instead of a key and a value
        // per head. 0 for every standard-attention model.
        long rawKvLoraRank = meta.GetLong($"{arch}.attention.kv_lora_rank", -1);
        int kvLoraRank = rawKvLoraRank > 0 ? (int)rawKvLoraRank : 0;

        // DeepSeek V2/V3 keep their first block dense while the rest route.
        long rawLeadingDense = meta.GetLong($"{arch}.leading_dense_block_count", -1);
        int leadingDenseLayers = rawLeadingDense > 0 ? (int)rawLeadingDense : 0;
        // Multi-head Latent Attention (DeepSeek V2/V3, Kimi, Moonlight). Supported
        // for the fused layout llama.cpp converts: attn_kv_a_mqa → norm →
        // (kv_lora_rank | rope) and attn_kv_b holding k_nope ‖ v per head. The
        // newer split conversion (attn_k_b + attn_v_b) is a different binding and
        // must fail loudly rather than read the wrong tensor, and a file with no
        // kv_lora_rank cannot be sized at all.
        string? mlaKvA = meta.Tensors
            .Select(t => t.Name)
            .FirstOrDefault(n => n.EndsWith(".attn_kv_a_mqa.weight", StringComparison.Ordinal));
        if (mlaKvA != null)
        {
            if (meta.Tensors.Any(t => t.Name.EndsWith(".attn_k_b.weight", StringComparison.Ordinal)))
                throw new NotSupportedException(
                    $"Tensor '{mlaKvA}' makes this a Multi-head Latent Attention (MLA) model in the " +
                    "split k_b/v_b layout, which SharpMind does not bind. Re-convert it with a " +
                    "llama.cpp that writes the fused attn_kv_b tensor.");
            if (kvLoraRank == 0)
                throw new NotSupportedException(
                    $"Tensor '{mlaKvA}' makes this a Multi-head Latent Attention (MLA) model, but the " +
                    $"file carries no {arch}.attention.kv_lora_rank, so the compressed KV width is " +
                    "unknown and the model cannot be sized.");
        }


        long rawTie = meta.GetLong($"{arch}.tie_word_embeddings", -1);
        bool? tieWordEmbeddings = rawTie >= 0 ? (rawTie != 0) : null;

        long rawNormType = meta.GetLong($"{arch}.norm_type", -1);
        int? normTypeOverride = rawNormType >= 0 ? (int)rawNormType : null;

        long rawExpertCount = meta.GetLong($"{arch}.expert_count", -1);
        int expertCount = rawExpertCount > 0 ? (int)rawExpertCount : 8;
        long rawTopK = meta.GetLong($"{arch}.expert_used_count", -1);
        int topKExperts = rawTopK > 0 ? (int)rawTopK : 2;
        long rawMoeLatent = meta.GetLong($"{arch}.moe_latent_size", -1);
        int moeLatentSize = rawMoeLatent > 0 ? (int)rawMoeLatent : 0;

        // Read expert_weights_norm if present (deepseek2/exaone-moe). Missing key
        // means false for qwen2moe/olmoe semantics; keep default false unless explicitly set.
        bool normTopKProb = false;
        long rawNormW = meta.GetLong($"{arch}.expert_weights_norm", -2);
        if (rawNormW >= 0)
            normTopKProb = rawNormW != 0;

        // expert_gating_func: 1 = softmax, 2 = sigmoid (DeepSeek V3 / Moonlight).
        // llama.cpp treats the absent key as softmax for DeepSeek V2/V2.5; any
        // other value is a gating function this engine does not implement, and
        // silently falling back to softmax would route every token wrong.
        MoEGatingFunc expertGating = MoEGatingFunc.Softmax;
        long rawGating = meta.GetLong($"{arch}.expert_gating_func", 0);
        if (rawGating is 0 or (long)MoEGatingFunc.Softmax)
            expertGating = MoEGatingFunc.Softmax;
        else if (rawGating == (long)MoEGatingFunc.Sigmoid)
            expertGating = MoEGatingFunc.Sigmoid;
        else
            throw new NotSupportedException(
                $"{arch}.expert_gating_func = {rawGating} is not implemented; supported values are " +
                $"{nameof(MoEGatingFunc.Softmax)} (1) and {nameof(MoEGatingFunc.Sigmoid)} (2).");

        // ZONOS3's router selects top-k on logits + bias, then softmaxes only the
        // selected logits (llama.cpp SOFTMAX_WEIGHT).
        if (arch.StartsWith("zonos3", StringComparison.OrdinalIgnoreCase))
            expertGating = MoEGatingFunc.SoftmaxWeight;

        // DeepSeek V3 scales the routed branch after renormalising (Moonlight:
        // 2.446). llama.cpp ignores 0 and 1.
        float expertWeightsScale = (float)meta.GetFloat($"{arch}.expert_weights_scale", 0f);

        // Qwen1.5-MoE sizes the routed experts and the shared expert separately:
        // feed_forward_length (5632) is the SHARED expert, while the routed
        // experts are expert_feed_forward_length (1408) wide. Falling back to
        // ffnDim for the experts would size every expert weight guard to 5632,
        // which the 1408-wide expert planes can never satisfy.
        long rawExpertFfn = meta.GetLong($"{arch}.expert_feed_forward_length", -1);
        int expertFfnDim = rawExpertFfn > 0 ? (int)rawExpertFfn : 0;
        long rawSharedFfn = meta.GetLong($"{arch}.expert_shared_feed_forward_length", -1);
        int sharedExpertFfnDim = rawSharedFfn > 0 ? (int)rawSharedFfn : 0;

        // DeepSeek-V2/V3 write only the *count* of shared experts and convert
        // them fused: n_shared 1408-wide experts become one 2816-wide tensor
        // (ffn_gate_shexp is [hidden, 2816]). The single-shared-expert FFN path
        // then needs the fused width, not one expert's.
        long rawSharedCount = meta.GetLong($"{arch}.expert_shared_count", -1);
        if (sharedExpertFfnDim == 0 && rawSharedCount > 0 && expertFfnDim > 0)
            sharedExpertFfnDim = (int)rawSharedCount * expertFfnDim;

        long rawSlidingWindow = meta.GetLong($"{arch}.attention.sliding_window", -1);
        int slidingWindowSize = rawSlidingWindow > 0 ? (int)rawSlidingWindow : 0;
        // BERT-family encoders use learned absolute position embeddings (a GPT-2
        // style [context, hidden] table); xlnet uses relative positions and has no
        // such table. Only xlnet is NoPE.
        bool isBertFamily = arch.StartsWith("bert", StringComparison.OrdinalIgnoreCase)
            || arch.StartsWith("roberta", StringComparison.OrdinalIgnoreCase)
            || arch.StartsWith("albert", StringComparison.OrdinalIgnoreCase)
            || arch.StartsWith("xlm-roberta", StringComparison.OrdinalIgnoreCase);
        PositionalEncoding positionalEncoding = isBertFamily
            ? PositionalEncoding.Learned
            : arch.StartsWith("xlnet", StringComparison.OrdinalIgnoreCase)
                ? PositionalEncoding.NoPE
                : PositionalEncoding.RoPE;

        // BERT token-type (segment) embedding rows and the encoder pooling
        // strategy. Both are harmless for single-sequence encode when absent.
        long rawTokenTypes = meta.GetLong("tokenizer.ggml.token_type_count", -1);
        int numTokenTypes = rawTokenTypes > 0 ? (int)rawTokenTypes : 0;
        long rawPooling = meta.GetLong($"{arch}.pooling_type", -1);
        PoolingType pooling = rawPooling >= 0 ? (PoolingType)(int)rawPooling : PoolingType.None;

        // Fallback: ministral and mistral3 use sliding-window attention by
        // default. When the GGUF omits the key, assume a 4096-token window
        // so the KV cache is capped and the model can load without OOM.
        if (slidingWindowSize <= 0 &&
            (string.Equals(arch, "ministral", StringComparison.OrdinalIgnoreCase) ||
             string.Equals(arch, "mistral3", StringComparison.OrdinalIgnoreCase)))
        {
            slidingWindowSize = Math.Min(4096, maxSeqLen);
        }

        // Gemma-3: sliding-window attention with full-attention layers at
        // il % period == period - 1 (layers 5, 11, 17 for 18 blocks), and a
        // distinct RoPE base for the windowed layers (10_000 vs 1_000_000).
        // llama.cpp defaults swa_period=6 and the SWA base to 10_000 when the
        // GGUF omits sliding_window_pattern / rope.freq_base_swa, which this
        // file (Unsloth gemma-3-270m) does — matching the model's own config
        // (rope_local_base_freq=10000, rope_theta=1000000).
        bool isGemma3Family = arch.StartsWith("gemma3", StringComparison.OrdinalIgnoreCase) ||
                              arch.StartsWith("gemma4", StringComparison.OrdinalIgnoreCase);
        int? slidingWindowPattern = null;
        if (slidingWindowSize > 0)
        {
            long rawPattern = meta.GetLong($"{arch}.attention.sliding_window_pattern", -1);
            slidingWindowPattern = rawPattern > 0
                ? (int)rawPattern
                : isGemma3Family ? 6 : null;

            if (ropeThetaSwaValue == null && isGemma3Family)
                ropeThetaSwaValue = 10_000f;
        }

        // LFM3 stores an explicit bool array (one entry per block) instead of a
        // period: true = sliding-window, false = global attention. The array is
        // independent of the conv/attn split, which comes from head_count_kv.
        bool[]? swaLayers = GetBoolArray(meta, $"{arch}.attention.sliding_window_pattern");
        if (swaLayers is { Length: > 0 } && swaLayers.Length != numLayers)
            swaLayers = null;

        return new ModelConfig
        {
            Architecture = arch,
            VocabSize = vocabSize,
            HiddenDim = hiddenDim,
            NumLayers = numLayers,
            NumLoops = numLoops,
            LoopStart = loopStart,
            LoopEnd = loopEnd,
            SkipLoopFinalNorm = skipLoopFinalNorm,
            MhcStart = mhcStart,
            MhcEnd = mhcEnd,
            MhcStreams = mhcStreams,
            MhcIterations = mhcIterations,
            MhcFixedIdentity = mhcFixedIdentity,
            MhcPreScale = mhcPreScale,
            NextnPredictLayers = nextnPredictLayers,
            NumHeads = numHeads,
            NumKvHeads = numKvHeads,
            LayerKvHeads = layerKvHeads,
            ShortConvCacheLength = (int)meta.GetLong($"{arch}.shortconv.l_cache", 3),
            FfnDim = ffnDim,
            MaxSeqLen = maxSeqLen,
            RopeTheta = ropeTheta,
            RopeThetaSwa = ropeThetaSwaValue,
            NormEps = meta.GetFloat($"{arch}.attention.layer_norm_rms_epsilon",
                      meta.GetFloat($"{arch}.attention.layer_norm_epsilon",
                      meta.GetFloat("rms_norm_eps", 1e-5f))),
            KeyLength = keyLength,
            ValueLength = valueLength,
            KeyLengthSwa = keyLengthSwa,
            ValueLengthSwa = valueLengthSwa,
            RopeDimSwa = ropeDimSwa,
            PerLayerEmbdDim = perLayerEmbdDim,
            SharedKvLayers = sharedKvLayers,
            AttentionScale = attentionScale,
            SsmConvKernel = ssmConvKernel,
            SsmInnerSize = ssmInnerSize,
            SsmStateSize = ssmStateSize,
            SsmTimeStepRank = ssmTimeStepRank,
            SsmGroupCount = ssmGroupCount,
            FullAttentionInterval = fullAttentionInterval,
            GatedAttentionOutput = isQwen35,
            HeadGatedAttention = arch.StartsWith("lfm3", StringComparison.OrdinalIgnoreCase) ||
                arch.StartsWith("zonos3", StringComparison.OrdinalIgnoreCase),
            RmsNormValue = arch.StartsWith("gemma4", StringComparison.OrdinalIgnoreCase),
            FinalLogitSoftcap = finalLogitSoftcap,
            HeadDimOverride = headDimOverride,
            RopeDim = ropeDim,
            RopeScalingType = ropeScalingType,
            RopeScalingFactor = ropeScalingFactor,
            RopeOriginalContextLength = ropeOriginalContextLength,
            RopeLowFreqFactor = ropeLowFreqFactor,
            RopeHighFreqFactor = ropeHighFreqFactor,
            RopeYarnLogMultiplier = ropeYarnLogMultiplier,
            KvLoraRank = kvLoraRank,
            LeadingDenseLayers = leadingDenseLayers,
            TieWordEmbeddings = tieWordEmbeddings,
            NormTypeOverride = normTypeOverride,
            NumExperts = expertCount,
            TopKExperts = topKExperts,
            MoeLatentSize = moeLatentSize,
            // Routed experts are a property of the file, not of the arch string:
            // the tensor directory is the authority, and the preset table is only
            // a hint (see ModelFactory.ResolveFfnKind).
            HasRoutedExperts = TransformerWeights.IsMoEGguf(meta.Tensors),
            ExpertFfnDim = expertFfnDim,
            SharedExpertFfnDim = sharedExpertFfnDim,
            HasSharedExpertGate = meta.Tensors.Any(t =>
                t.Name.Contains("gate_inp_shexp", StringComparison.OrdinalIgnoreCase)),
            HasRouterBias = meta.Tensors.Any(t =>
                t.Name.Contains("exp_probs_b", StringComparison.OrdinalIgnoreCase)),
            ExpertGating = expertGating,
            ExpertWeightsScale = expertWeightsScale,
            SlidingWindowSize = slidingWindowSize,
            SlidingWindowPattern = slidingWindowPattern,
            SwaLayers = swaLayers,
            IsHybridSlidingWindow = slidingWindowSize > 0
                && (isGemma3Family || swaLayers is { Length: > 0 }),
            NormTopKProb = normTopKProb,
            PositionalEncoding = positionalEncoding,
            NumTokenTypes = numTokenTypes,
            Pooling = pooling,
            PostNormResidual = isBertFamily,
        };
    }

    public static Tokenizer? LoadTokenizerFromMeta(ModelMetaData meta, int maxVocabSize = 0)
    {
        var tokens = GetStringArray(meta, "tokenizer.ggml.tokens");
        if (tokens == null || tokens.Length == 0) return null;

        // Cap the token list to maxVocabSize to prevent IDs beyond the GGUF
        // embedding tensor's capacity. The SentencePiece / BPE encoder won't
        // produce token IDs beyond this range, which would otherwise result in
        // zero-embedding lookups.
        if (maxVocabSize > 0 && tokens.Length > maxVocabSize)
            tokens = tokens.AsSpan(0, maxVocabSize).ToArray();

        var types = GetIntArray(meta, "tokenizer.ggml.token_type");
        var merges = GetStringArray(meta, "tokenizer.ggml.merges");
        var scores = GetFloatArray(meta, "tokenizer.ggml.scores");

        int bosId = (int)meta.GetLong("tokenizer.ggml.bos_token_id", 1);
        int eosId = (int)meta.GetLong("tokenizer.ggml.eos_token_id", 2);

        try
        {
            string arch = meta.GetString("general.architecture") ?? "";
            string? pre = meta.GetString("tokenizer.ggml.pre") is { Length: > 0 } p ? p : null;
            string? tokenizerModel = meta.GetString("tokenizer.ggml.model") is { Length: > 0 } tm ? tm : null;
            return Tokenizer.FromGguf(tokens, merges, types, bosId, eosId, scores, arch, pre, tokenizerModel);
        }
        catch (Exception ex)
        {
            SanityChecks.WriteLine($"GgufLoader: GGUF tokenizer construction failed: {ex.Message}");
            return null;
        }
    }

    private static void InjectMissingTemplateTokens(
        ModelMetaData meta, ref ModelConfig config, Tokenizer tokenizer)
    {
        string? template = meta.GetChatTemplate();
        if (string.IsNullOrEmpty(template)) return;

        var candidates = new HashSet<string>();
        foreach (Match m in RegexGenerated.ChatTemplateRegex.Matches(template))
            candidates.Add(m.Value);

        if (candidates.Count == 0) return;

        int added = 0;
        foreach (string token in candidates)
        {
            // Register template tokens as specials so SplitOnSpecials matches
            // them (e.g. TinyLlama's <|user|>). Tokens already in the vocab get
            // their existing ID; genuinely missing tokens are appended and the
            // tensor is zero-padded to accommodate them during weight loading.
            if (!tokenizer.Vocab.Contains(token))
                config = config with { VocabSize = config.VocabSize + 1 };
            tokenizer.AddAdditionalToken(token);
            added++;
        }

        if (added > 0)
            SanityChecks.WriteLine($"GgufLoader: ensured {added} template tokens are registered as specials");
    }

    public static void Load(
        string ggufPath,
        string? tokenizerPath,
        out ModelMetaData meta,
        out ModelConfig config,
        out Tokenizer? tokenizer)
    {
        meta = LoadMeta(ggufPath);
        config = LoadConfig(meta)
            ?? throw new InvalidDataException(
                $"The GGUF file '{ggufPath}' has no readable architecture configuration.");

        // Disabled: GGUF-exported rope_freqs.weight is often all-1.0 (bug),
        // causing all RoPE pairs to rotate by angle = pos (wrong). Theta-
        // based computation produces correct frequencies and is used instead.
        // float[]? ropeFreqs = LoadPrecomputedRopeFreqs(ggufPath, meta);
        // if (ropeFreqs != null) config = config with { PrecomputedRopeFreqs = ropeFreqs };

        // gemma4 repurposes rope_freqs.weight as per-pair frequency factors
        // (llama.cpp proportional RoPE): the effective angle is
        // pos * theta^(-2i/d) / freq_factor[i]. Exporters leave the low bands
        // at 1.0 and set the high bands to a huge sentinel so they do not
        // rotate. Only full-attention layers carry them.
        if (config.Architecture?.StartsWith("gemma4", StringComparison.OrdinalIgnoreCase) == true)
        {
            float[]? ropeFreqFactors = LoadPrecomputedRopeFreqs(ggufPath, meta);
            if (ropeFreqFactors != null)
                config = config with { RopeFreqFactors = ropeFreqFactors };
        }

        // Extend VocabSize to cover the full GGUF token list.
        // Some GGUFs store control/special tokens beyond the embedding tensor
        // dimension (e.g. TinyLlama Chat's <|user|> tokens at index 32000+).
        // The tensor padding code in LoadSingleTensor zero-pads the extra rows.
        var allTokens = GetStringArray(meta, "tokenizer.ggml.tokens");
        if (allTokens != null && allTokens.Length > config.VocabSize)
            config = config with { VocabSize = allTokens.Length };

        tokenizer = LoadTokenizerFromMeta(meta, config.VocabSize);

        if (tokenizer == null && !string.IsNullOrEmpty(tokenizerPath) && File.Exists(tokenizerPath))
        {
            try
            {
                string arch = meta.GetString("general.architecture") ?? "";
                string tokModel = meta.GetString("tokenizer.ggml.model") ?? "";

                if (arch.Contains("qwen", StringComparison.OrdinalIgnoreCase) || tokModel.Contains("qwen", StringComparison.OrdinalIgnoreCase))
                {
                    tokenizer = Tokenizer.FromQwen(tokenizerPath);
                }
                else if (arch.Contains("llama", StringComparison.OrdinalIgnoreCase))
                {
                    tokenizer = Tokenizer.FromLlama(tokenizerPath);
                }
                else if (arch.Contains("mistral", StringComparison.OrdinalIgnoreCase)
                      || arch.Contains("ministral", StringComparison.OrdinalIgnoreCase))
                {
                    tokenizer = Tokenizer.FromMistral(tokenizerPath);
                }
                else
                {
                    tokenizer = Tokenizer.FromFile(tokenizerPath);
                }
            }
            catch (Exception ex)
            {
                SanityChecks.WriteLine($"GgufLoader: external tokenizer file failed: {ex.Message}");
                tokenizer = null;
            }
        }

        if (tokenizer != null)
            InjectMissingTemplateTokens(meta, ref config, tokenizer);
    }

    private static float[]? LoadPrecomputedRopeFreqs(string ggufPath, ModelMetaData meta)
    {
        var ropeFreqsInfo = meta.Tensors.FirstOrDefault(t => t.Name == "rope_freqs.weight");
        if (ropeFreqsInfo.Shape == null || ropeFreqsInfo.Shape.Length == 0) return null;

        int count = 1;
        foreach (int d in ropeFreqsInfo.Shape) count *= d;
        if (count == 0 || ropeFreqsInfo.Dtype != QuantDType.F32) return null;

        float[] result = new float[count];
        try
        {
            using var mmf = MemoryMappedFile.CreateFromFile(ggufPath, FileMode.Open, null, 0, MemoryMappedFileAccess.Read);
            using var stream = mmf.CreateViewStream(0, 0, MemoryMappedFileAccess.Read);
            long dataPos = meta.DataOffset + ropeFreqsInfo.Offset;
            stream.Position = dataPos;
            using var reader = new BinaryReader(stream);
            for (int i = 0; i < count; i++)
                result[i] = reader.ReadSingle();
            return result;
        }
        catch
        {
            return null;
        }
    }
}
