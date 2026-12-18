using SharpMind.Core.Quantization;
using SharpMind.Core.Tensors;
using SharpMind.Model.Config;
using SharpMind.Model.Format;

namespace SharpMind.Model;

/// <summary>Metadata for one weight tensor: file offset, byte size, quantization dtype.</summary>
public readonly record struct TensorMeta(long Offset, int Size, QuantDType Dtype);

/// <summary>Container for a Transformer's weights — all weights loaded into memory.</summary>
public abstract class TransformerWeights : IDisposable
{
    public ModelConfig Config { get; }
    public Tensor<float> EmbeddingWeight { get; }
    // Lazy's default mode is thread-safe: a GPU engine and a Medusa generator can ask at the same time.
    private Lazy<Tensor<float>>? _lmHead;
    // The factory a lazily loaded head rebuilds itself from, retained so
    // DisposeMaterializedLmHead can re-arm the lazy instead of leaving a disposed tensor.
    private Func<Tensor<float>>? _lmHeadFactory;

    /// <summary>
    /// The untied output head as floats, or null for a tied model. A head loaded from a file is
    /// dequantized from <see cref="RawLmHead"/> on first access: the CPU projection reads the raw
    /// bytes, so only float consumers (Medusa, a GPU head without an on-device kernel, training
    /// export) pay for this copy, and which of them runs is not known at load.
    /// </summary>
    public Tensor<float>? LmHeadWeight => _lmHead?.Value;

    /// <summary>True when the model has its own output head, whether or not its floats exist yet.</summary>
    public bool HasLmHead => _lmHead is not null;

    public void SetLmHead(Tensor<float> head)
    {
        _lmHeadFactory = null;
        _lmHead = new Lazy<Tensor<float>>(head);
    }

    /// <summary>Registers an output head whose floats <paramref name="dequantize"/> builds on first access.</summary>
    internal void SetLazyLmHead(Func<Tensor<float>> dequantize)
    {
        _lmHeadFactory = dequantize;
        _lmHead = new Lazy<Tensor<float>>(dequantize);
    }
    public Tensor<float> FinalNormWeight { get; }
    public Tensor<float>? FinalNormBias { get; }

    /// <summary>Full AttnRes query for the final bank route (zonos3).</summary>
    public Tensor<float>? OutputResScore { get; set; }

    /// <summary>
    /// GPT-2 style learned positional embeddings [MaxSeqLen, HiddenDim]. Present
    /// only when <see cref="ModelConfig.PositionalEncoding"/> is
    /// <see cref="Config.PositionalEncoding.Learned"/>; null for NoPE/RoPE/ALiBi.
    /// </summary>
    public Tensor<float>? PositionEmbedding { get; }

    /// <summary>
    /// BERT-family token-type (segment) embeddings [NumTokenTypes, HiddenDim].
    /// Present only when <see cref="ModelConfig.NumTokenTypes"/> is &gt; 0. A
    /// single-sequence encode adds row 0 to every token.
    /// </summary>
    public Tensor<float>? TokenTypeEmbedding { get; }

    // Raw quantized data for non-block tensors (embedding, lm_head)
    public byte[]? RawEmbedding { get; set; }
    public QuantDType? RawEmbeddingDtype { get; set; }
    public byte[]? RawLmHead { get; set; }
    public QuantDType? RawLmHeadDtype { get; set; }

    // Gemma-4 per-layer embeddings (PLE). The per-layer token table is kept as raw
    // quantized bytes (Q5_K ~1.94 GB for gemma-4-E4B); rows are read on demand and
    // never expanded to floats (a float copy would be ~11 GB).
    /// <summary>PLE model projection [HiddenDim, PerLayerTotalDim] as floats.</summary>
    public Tensor<float>? PerLayerModelProj { get; set; }
    /// <summary>PLE RMSNorm weight over the per-layer dimension [PerLayerEmbdDim].</summary>
    public Tensor<float>? PerLayerProjNormW { get; set; }
    /// <summary>Raw quantized <c>per_layer_token_embd.weight</c> bytes, or null.</summary>
    public byte[]? RawPerLayerTokEmbd { get; set; }
    /// <summary>Quantization format of <see cref="RawPerLayerTokEmbd"/>.</summary>
    public QuantDType? RawPerLayerTokEmbdDtype { get; set; }

    // Per-block weights (Attention, FFN, Norms)
    public BlockWeights[] Blocks { get; }

    private bool _releaseRawAfterRepack;

    /// <summary>
    /// When true, a layer that fully repacks a quantized tensor lets its owning
    /// block drop the raw bytes, so the resident peak becomes the repack instead
    /// of raw + repack. Opt-in because the eviction is irreversible: this weights
    /// instance cannot back a second transformer afterwards. Streaming ignores it
    /// (pooled raw buffers must round-trip through unload).
    /// </summary>
    public bool ReleaseRawAfterRepack
    {
        get => _releaseRawAfterRepack;
        set
        {
            _releaseRawAfterRepack = value;
            foreach (var block in Blocks)
                block.CanReleaseRawAfterRepack = value;
        }
    }

    /// <summary>True after any block dropped raw bytes under <see cref="ReleaseRawAfterRepack"/>.</summary>
    public bool RawEvicted
    {
        get
        {
            foreach (var block in Blocks)
                if (block.RawWasReleased) return true;
            return false;
        }
    }

    // GGUF metadata
    public Format.ModelMetaData? GgufMeta { get; set; }
    public string? GgufPath { get; set; }
    public bool IsMoE { get; set; }

    // The loader used during InitializeWeights
    protected IModelLoader? Loader { get; }

    /// <summary>
    /// Allocates the raw quantized buffer a block tensor is read into. The base returns a
    /// fresh array; <see cref="TransformerWeightsStreaming"/> overrides this with a reused
    /// <see cref="Core.Memory.ByteBufferPool"/> buffer so the layer rotation stays
    /// allocation-free. Top-level (embedding/head) tensors keep fresh arrays — they are
    /// loaded once and never returned. MoE expert residency will extend the same seam.
    /// </summary>
    public virtual byte[] AllocateRawBuffer(int byteCount) => new byte[byteCount];

    protected TransformerWeights(
        ModelConfig config,
        Tensor<float> embedding,
        Tensor<float>? lmHead,
        Tensor<float> finalNormW,
        Tensor<float>? finalNormB,
        BlockWeights[] blocks,
        IModelLoader? loader,
        Tensor<float>? positionEmbedding = null,
        Tensor<float>? tokenTypeEmbedding = null)
    {
        Config = config;
        EmbeddingWeight = embedding;
        _lmHead = lmHead is null ? null : new Lazy<Tensor<float>>(lmHead);
        FinalNormWeight = finalNormW;
        FinalNormBias = finalNormB;
        Blocks = blocks;
        foreach (var block in blocks)
            block.CanReleaseRawAfterRepack = _releaseRawAfterRepack;
        Loader = loader;
        PositionEmbedding = positionEmbedding;
        TokenTypeEmbedding = tokenTypeEmbedding;
    }

    /// <summary>Initialises weights using the stored <see cref="IModelLoader"/>.
    /// Called after construction — must be called exactly once.</summary>
    public abstract void InitializeWeights(IProgress<float>? progress = null, CancellationToken? cancellationToken = null);

    public void Dispose()
    {
        Dispose(true);
        GC.SuppressFinalize(this);
    }

    protected virtual void Dispose(bool disposing)
    {
        if (disposing)
        {
            EmbeddingWeight.Dispose();
            if (_lmHead is { IsValueCreated: true }) _lmHead.Value.Dispose();
            _lmHead = null;
            _lmHeadFactory = null;
            FinalNormWeight.Dispose();
            FinalNormBias?.Dispose();
            OutputResScore?.Dispose();
            PositionEmbedding?.Dispose();
            TokenTypeEmbedding?.Dispose();
            foreach (var block in Blocks) block.Dispose();
            // Drop the raw quantized byte[] references so the GC can reclaim
            // them the moment the owning graph is unreachable. They are LOH
            // data (one model's quantized weights can be hundreds of MB to
            // gigabytes); leaving them referenced until a rare compaction
            // ratchets process memory by ~one model footprint per unload.
            RawEmbedding = null;
            RawLmHead = null;
            RawPerLayerTokEmbd = null;
            PerLayerModelProj?.Dispose();
            PerLayerProjNormW?.Dispose();
        }
    }

    /// <summary>
    /// True for the untied output-head tensor names (<c>output.weight</c>,
    /// <c>lm_head.weight</c>) outside a block. Must match the routing in
    /// <see cref="ResolveTarget"/>; the loaders use it to send the head through
    /// <c>LoadSingleTensor</c> even when <see cref="LmHeadWeight"/> is still null
    /// (streaming loads create it lazily on first access).
    /// </summary>
    public static bool IsLmHeadTensorName(string name)
        => name.Equals("output.weight", StringComparison.OrdinalIgnoreCase)
           || name.Equals("lm_head.weight", StringComparison.OrdinalIgnoreCase);

    /// <summary>
    /// True for the gemma-4 per-layer token-embedding table
    /// (<c>per_layer_token_embd.weight</c>). It is loaded as raw quantized bytes and
    /// must never be routed through the generic token-embedding float path (which
    /// would materialize ~11 GB of floats).
    /// </summary>
    public static bool IsPerLayerTokenEmbeddingName(string name)
        => name.EndsWith(".weight", StringComparison.OrdinalIgnoreCase)
           && name.Contains("per_layer_token_embd", StringComparison.OrdinalIgnoreCase);

    /// <summary>True when the lazy untied head has already been materialized.</summary>
    public bool LmHeadIsMaterialized => _lmHead is { IsValueCreated: true };

    /// <summary>
    /// Frees the float head <em>without</em> materializing it. Accessing
    /// <see cref="LmHeadWeight"/> would dequantize a Q8_0 head (~544 MB for
    /// Qwen2.5-1.5B) just to dispose it; callers that only need the raw bytes
    /// for the quantized projection should use this to release a head a consumer
    /// already forced, and otherwise leave it un-materialized. A head registered
    /// through <see cref="SetLazyLmHead"/> is re-armed from its raw bytes, so a
    /// later <see cref="LmHeadWeight"/> re-materializes it instead of handing out
    /// the disposed tensor.
    /// </summary>
    public void DisposeMaterializedLmHead()
    {
        if (_lmHead is not { IsValueCreated: true }) return;
        _lmHead.Value.Dispose();
        _lmHead = _lmHeadFactory is null ? _lmHead : new Lazy<Tensor<float>>(_lmHeadFactory);
    }

    /// <summary>
    /// Single source of truth for "does this GGUF describe a mixture-of-experts model?"
    /// </summary>
    /// <remarks>
    /// Every caller must use this, not a local subset of the patterns. The
    /// streaming path once used only <c>".exps."</c>, which misses qwen2moe's
    /// <c>ffn_gate_exps.weight</c> (no leading dot). That left
    /// <see cref="IsMoE"/> false there while the layers were still built as MoE
    /// from the architecture string, so every MoE tensor fell through to the
    /// dense ffn_gate branch: the router ended up with no weights and the
    /// forward threw "RawQuantizedData is null and no float fallback available".
    /// </remarks>
    public static bool IsMoEGguf(IEnumerable<TensorInfo> tensors) =>
        tensors.Any(t =>
            t.Name.Contains(".exps.", StringComparison.OrdinalIgnoreCase) ||
            t.Name.Contains("_exps", StringComparison.OrdinalIgnoreCase) ||
            t.Name.Contains("ffn_gate_inp", StringComparison.OrdinalIgnoreCase) ||
            (t.Name.Contains("ffn_gate", StringComparison.OrdinalIgnoreCase) && RegexGenerated.ExpertIndex.IsMatch(t.Name)));

    public (Tensor<float>? target, BlockWeights? block, string? rawField) ResolveTarget(string name)
    {
        // The token embedding tensor is exactly "token_embd.weight". Exclude
        // "token_embd_norm.weight" (LFM2's pre-embedding RMSNorm of the token
        // embedding) — routing it here overwrote the real Q8_0 embedding raw
        // bytes with the tiny [hidden] F32 norm weights, which then blew up the
        // logits decode with an access violation. Also exclude "per_layer_token_embd"
        // (gemma-3n/gemma-4), a separate per-layer table.
        if (name.EndsWith(".weight", StringComparison.OrdinalIgnoreCase)
            && name.Contains("token_embd", StringComparison.OrdinalIgnoreCase)
            && !name.Contains("token_embd_norm", StringComparison.OrdinalIgnoreCase)
            && !name.Contains("per_layer", StringComparison.OrdinalIgnoreCase))
            return (EmbeddingWeight, null, null);
        if (name.Contains("position_embd", StringComparison.OrdinalIgnoreCase)) return (PositionEmbedding, null, null);
        // BERT token-type (segment) embeddings. "token_types" never collides with
        // "token_embd", so it can sit before the token-embedding match above.
        if (name.Contains("token_types", StringComparison.OrdinalIgnoreCase)) return (TokenTypeEmbedding, null, null);
        // LFM2's output RMSNorm is stored as "token_embd_norm.weight" (the gguf
        // converter maps LLM_TENSOR_OUTPUT_NORM_LFM2 "model.embedding_norm" to
        // that name). Route it to the final norm, NOT the embedding — the strict
        // token_embd match above already excludes it, so it must land here.
        // BERT per-layer post-norms (attn_output_norm / layer_output_norm) contain
        // "output_norm" but belong to a block, not the global final norm — route
        // them to the per-layer branch below.
        if (name.Contains("output_res_score", StringComparison.OrdinalIgnoreCase))
            return (OutputResScore ??= new Tensor<float>(Config.HiddenDim), null, null);
        if (name.Contains("output_res_score", StringComparison.OrdinalIgnoreCase))
            return (OutputResScore ??= new Tensor<float>(Config.HiddenDim), null, null);
        bool isBertLayerNorm = name.Contains("attn_output_norm", StringComparison.OrdinalIgnoreCase)
            || name.Contains("layer_output_norm", StringComparison.OrdinalIgnoreCase);
        if ((name.Contains("output_norm", StringComparison.OrdinalIgnoreCase)
            || name.Contains("token_embd_norm", StringComparison.OrdinalIgnoreCase))
            && !isBertLayerNorm)
        {
            if (name.Contains("bias", StringComparison.OrdinalIgnoreCase)) return (FinalNormBias, null, null);
            return (FinalNormWeight, null, null);
        }
        if (name.Equals("output.weight", StringComparison.OrdinalIgnoreCase) || name.Equals("lm_head.weight", StringComparison.OrdinalIgnoreCase)) return (LmHeadWeight, null, null);

        // Gemma-4 per-layer-embedding globals. Both are F32 and small; allocating
        // them here (idempotent ??=) keeps the streaming metadata pass and the
        // global load agreeing on a non-null target.
        if (name.Contains("per_layer_model_proj", StringComparison.OrdinalIgnoreCase))
            return (PerLayerModelProj ??= new Tensor<float>(Config.HiddenDim, Config.PerLayerTotalDim), null, null);
        if (name.Contains("per_layer_proj_norm", StringComparison.OrdinalIgnoreCase))
            return (PerLayerProjNormW ??= new Tensor<float>(Config.PerLayerEmbdDim), null, null);

        var match = RegexGenerated.LayerIndexDotNDot.Match(name);
        int bIdx = -2;
        if (match.Success && int.TryParse(match.Groups[1].Value, out int storedIdx))
            bIdx = Config.MapStoredLayerIndexToPhysical(storedIdx);
        if (bIdx >= 0 && bIdx < Blocks.Length)
        {
            var block = Blocks[bIdx];
            // A leading dense block in a routed file has no router and no expert
            // planes: its ffn_* tensors are the ordinary gated FFN. Every MoE
            // branch below keys off this, not off IsMoE alone.
            bool moeLayer = IsMoE && !Config.IsDenseFfnLayer(bIdx);

            // SenseNova-Loop mHC routers: F32-only block tensors loaded through
            // ResolveFloatTarget (weight [streams*hidden, routerOut], bias [routerOut]).
            if (name.Contains("hc_attn_fn", StringComparison.OrdinalIgnoreCase) ||
                name.Contains("hc_ffn_fn", StringComparison.OrdinalIgnoreCase))
                return (null, block, null);

            // Qwen3.5 Gated DeltaNet tensors. These must be matched before the
            // generic attention/FFN branches: "attn_qkv" contains "attn_q", and
            // "ssm_alpha" contains "ssm_a". Newer converters fuse QKV+gate and
            // beta+alpha into two tensors; ModelLoaderBase splits those rows.
            if (Config.IsRecurrentLayer(bIdx))
            {
                if (name.Contains("ssm_beta_alpha", StringComparison.OrdinalIgnoreCase)) return (null, block, "RawWBetaAlphaFused");
                if (name.Contains("ssm_alpha", StringComparison.OrdinalIgnoreCase)) return (null, block, "RawWAlpha");
                if (name.Contains("ssm_beta", StringComparison.OrdinalIgnoreCase)) return (null, block, "RawWBeta");
                if (name.Contains("ssm_out", StringComparison.OrdinalIgnoreCase)) return (null, block, "RawWOut");
                if (name.Contains("ssm_conv1d", StringComparison.OrdinalIgnoreCase)) return (null, block, null);
                if (name.Contains("ssm_dt", StringComparison.OrdinalIgnoreCase)) return (null, block, null);
                if (name.Contains("ssm_norm", StringComparison.OrdinalIgnoreCase)) return (null, block, null);
                if (name.Contains("ssm_a", StringComparison.OrdinalIgnoreCase)) return (null, block, null);
                if (name.Contains("attn_qkv_gate", StringComparison.OrdinalIgnoreCase)) return (null, block, "RawWqkvGateFused");
                if (name.Contains("attn_qkv", StringComparison.OrdinalIgnoreCase)) return (null, block, "RawWqkvFull");
                if (name.Contains("attn_gate", StringComparison.OrdinalIgnoreCase)) return (null, block, "RawWGate");
            }

            if (name.Contains("bias", StringComparison.OrdinalIgnoreCase))
            {
                // DeepSeek V3's router selection bias (ffn_exp_probs_b) is F32 and
                // float-only. It still has to be matched to the block: the loader
                // only consults ResolveFloatTarget when ResolveTarget hands back a
                // block, so an unmatched name left the bias silently all zeros.
                if (moeLayer && name.Contains("exp_probs_b", StringComparison.OrdinalIgnoreCase)) return (null, block, null);
                if (name.Contains("attn_q", StringComparison.OrdinalIgnoreCase) || name.Contains("q_proj", StringComparison.OrdinalIgnoreCase)) return (null, block, null);
                if (name.Contains("attn_k", StringComparison.OrdinalIgnoreCase) || name.Contains("k_proj", StringComparison.OrdinalIgnoreCase)) return (null, block, null);
                if (name.Contains("attn_v", StringComparison.OrdinalIgnoreCase) || name.Contains("v_proj", StringComparison.OrdinalIgnoreCase)) return (null, block, null);
                if (name.Contains("attn_output_norm", StringComparison.OrdinalIgnoreCase) || name.Contains("layer_output_norm", StringComparison.OrdinalIgnoreCase)) return (null, block, null);
                if (name.Contains("attn_output", StringComparison.OrdinalIgnoreCase) || name.Contains("o_proj", StringComparison.OrdinalIgnoreCase)) return (null, block, null);
                if (name.Contains("attn_norm", StringComparison.OrdinalIgnoreCase) || name.Contains("input_layernorm", StringComparison.OrdinalIgnoreCase)) return (null, block, null);
                if (name.Contains("ffn_norm", StringComparison.OrdinalIgnoreCase) || name.Contains("post_attention_layernorm", StringComparison.OrdinalIgnoreCase)) return (null, block, null);
                if (name.Contains("ffn_gate", StringComparison.OrdinalIgnoreCase) || name.Contains("ffn_up", StringComparison.OrdinalIgnoreCase)) return (null, block, null);
                if (name.Contains("ffn_down", StringComparison.OrdinalIgnoreCase)) return (null, block, null);
            }
            else
            {
                if (name.Contains("attn_res_score", StringComparison.OrdinalIgnoreCase)) return (null, block, null);
                if (name.Contains("ffn_res_score", StringComparison.OrdinalIgnoreCase)) return (null, block, null);
                if (name.Contains("post_attention_norm", StringComparison.OrdinalIgnoreCase)) return (null, block, null);
                if (name.Contains("post_ffw_norm", StringComparison.OrdinalIgnoreCase)) return (null, block, null);
                if (name.Contains("attn_q_norm", StringComparison.OrdinalIgnoreCase)) return (null, block, null);
                if (name.Contains("attn_k_norm", StringComparison.OrdinalIgnoreCase)) return (null, block, null);
                // Gemma-4 per-layer-embedding block tensors (F32, float path).
                if (name.Contains("inp_gate", StringComparison.OrdinalIgnoreCase)) return (null, block, null);
                // MTP head tensors are float (eh_proj is read as a matrix) and must
                // be matched before the generic ".proj.weight" rule below.
                if (name.Contains("nextn.", StringComparison.OrdinalIgnoreCase))
                {
                    if (name.Contains("shared_head_head", StringComparison.OrdinalIgnoreCase) ||
                        name.Contains("embed_tokens", StringComparison.OrdinalIgnoreCase))
                        throw new NotSupportedException(
                            $"'{name}' is a separate MTP head tensor; only a shared output head is supported.");
                    return (null, block, null);
                }
                if (name.Contains(".proj.weight", StringComparison.OrdinalIgnoreCase)) return (null, block, null);
                if (name.Contains("layer_output_scale", StringComparison.OrdinalIgnoreCase)) return (null, block, null);
                if (name.Contains("post_norm", StringComparison.OrdinalIgnoreCase)) return (null, block, null);
                // Fused QKV (e.g. Phi-3: "blk.N.attn_qkv.weight") must be matched
                // BEFORE the individual attn_q/attn_k/attn_v substring checks,
                // because "attn_qkv".Contains("attn_q") is true.
                if (name.Contains("attn_qkv", StringComparison.OrdinalIgnoreCase)) return (null, block, "RawWqkv");
                // MLA's three tensors, also before attn_k/attn_v: attn_kv_a_mqa and
                // attn_kv_b both contain "attn_k". They are always float (the
                // absorbed decode reads kv_b as a matrix), so no raw field.
                if (name.Contains("attn_kv_a_norm", StringComparison.OrdinalIgnoreCase)) return (null, block, null);
                // kv_a quantises like any other projection; kv_b must stay float
                // because the absorbed decode reads it as a matrix.
                if (name.Contains("attn_kv_a_mqa", StringComparison.OrdinalIgnoreCase)) return (null, block, "RawWk");
                if (name.Contains("attn_kv_b", StringComparison.OrdinalIgnoreCase)) return (null, block, null);
                // Per-head attention gate (LFM3/ZONOS3, F32 or quantized). The
                // float target maps to BlockWeights.AttnGate.
                if (name.Contains("attn_gate", StringComparison.OrdinalIgnoreCase)) return (null, block, null);
                if (name.Contains("attn_q", StringComparison.OrdinalIgnoreCase) || name.Contains("q_proj", StringComparison.OrdinalIgnoreCase)) return (null, block, "RawWq");
                if (name.Contains("attn_k", StringComparison.OrdinalIgnoreCase) || name.Contains("k_proj", StringComparison.OrdinalIgnoreCase)) return (null, block, "RawWk");
                if (name.Contains("attn_v", StringComparison.OrdinalIgnoreCase) || name.Contains("v_proj", StringComparison.OrdinalIgnoreCase)) return (null, block, "RawWv");
                if (name.Contains("attn_output_norm", StringComparison.OrdinalIgnoreCase) || name.Contains("layer_output_norm", StringComparison.OrdinalIgnoreCase)) return (null, block, null);
                if (name.Contains("attn_output", StringComparison.OrdinalIgnoreCase) || name.Contains("o_proj", StringComparison.OrdinalIgnoreCase)) return (null, block, "RawWo");
                if (name.Contains("attn_norm", StringComparison.OrdinalIgnoreCase) || name.Contains("input_layernorm", StringComparison.OrdinalIgnoreCase)) return (null, block, null);
                if (name.Contains("ffn_norm", StringComparison.OrdinalIgnoreCase) || name.Contains("post_attention_layernorm", StringComparison.OrdinalIgnoreCase)) return (null, block, null);

                // MoE shared expert (Qwen1.5-MoE). Matched BEFORE the routed-expert
                // branch because "ffn_gate_shexp" also contains "ffn_gate" — routing
                // it as an expert or as the router would bind it to the wrong weight.
                if (moeLayer && name.Contains("_shexp", StringComparison.OrdinalIgnoreCase))
                {
                    // ffn_gate_inp_shexp is the F32 sigmoid gate row; let the float
                    // path fill SharedGateInp rather than short-circuiting on raw bytes.
                    if (name.Contains("gate_inp", StringComparison.OrdinalIgnoreCase))
                        return (null, block, null);
                    if (name.Contains("ffn_gate", StringComparison.OrdinalIgnoreCase))
                        return (null, block, "RawWSharedGate");
                    if (name.Contains("ffn_up", StringComparison.OrdinalIgnoreCase))
                        return (null, block, "RawWSharedUp");
                    if (name.Contains("ffn_down", StringComparison.OrdinalIgnoreCase))
                        return (null, block, "RawWSharedDown");
                    return (null, block, null);
                }

                // Latent bottleneck around a routed MoE (ZONOS3). These are not
                // expert planes; match them before the ffn_gate/up/down checks.
                if (moeLayer && name.Contains("ffn_latent_down", StringComparison.OrdinalIgnoreCase))
                    return (null, block, "RawWLatentDown");
                if (moeLayer && name.Contains("ffn_latent_up", StringComparison.OrdinalIgnoreCase))
                    return (null, block, "RawWLatentUp");

                bool isMoEExpert = moeLayer && (
                    name.Contains(".exps.", StringComparison.OrdinalIgnoreCase) ||
                    name.Contains("_exps", StringComparison.OrdinalIgnoreCase) ||
                    (name.Contains("ffn_gate", StringComparison.OrdinalIgnoreCase) && RegexGenerated.ExpertIndex.IsMatch(name)) ||
                    (name.Contains("ffn_up", StringComparison.OrdinalIgnoreCase) && RegexGenerated.ExpertIndex.IsMatch(name)) ||
                    (name.Contains("ffn_down", StringComparison.OrdinalIgnoreCase) && RegexGenerated.ExpertIndex.IsMatch(name)));
                if (isMoEExpert)
                {
                    var expMatch = RegexGenerated.ExpertIndex.Match(name);
                    if (expMatch.Success && int.TryParse(expMatch.Groups[1].Value, out int expIdx))
                    {
                        if (name.Contains("ffn_gate", StringComparison.OrdinalIgnoreCase))
                            return (null, block, $"RawWgateExp_{expIdx}");
                        if (name.Contains("ffn_up", StringComparison.OrdinalIgnoreCase))
                            return (null, block, $"RawWupExp_{expIdx}");
                        if (name.Contains("ffn_down", StringComparison.OrdinalIgnoreCase))
                            return (null, block, $"RawWdownExp_{expIdx}");
                    }
                    // Fused expert stack: "ffn_gate_exps"/"ffn_up_exps"/"ffn_down_exps"
                    // with no {e} index in the name. The loader splits the 3D tensor.
                    if (name.Contains("ffn_gate", StringComparison.OrdinalIgnoreCase))
                        return (null, block, "RawWgateExpFused");
                    if (name.Contains("ffn_up", StringComparison.OrdinalIgnoreCase))
                        return (null, block, "RawWupExpFused");
                    if (name.Contains("ffn_down", StringComparison.OrdinalIgnoreCase))
                        return (null, block, "RawWdownExpFused");
                    return (null, block, null);
                }

                if (moeLayer && name.Contains("ffn_gate", StringComparison.OrdinalIgnoreCase)
                    && !name.Contains("_shexp", StringComparison.OrdinalIgnoreCase))
                    // Routers are F32 in practice (llama.cpp always writes them unquantized),
                    // so no raw field is returned: that keeps the loader on the float path,
                    // which is what fills WRouter. Returning a raw field here made the loader
                    // store the bytes and return early, leaving the router with no weights —
                    // "RawQuantizedData is null and no float fallback available" at first
                    // forward. Without this guard the name fell through to the dense
                    // ffn_gate branch below and was bound to the gated FFN's RawWgate.
                    return (null, block, null);

                // LFM2 short-conv (no-attention) block weights. The conv kernel is
                // always stored F32 so it loads via the float path, not as a raw field.
                if (name.Contains("shortconv.in_proj", StringComparison.OrdinalIgnoreCase)) return (null, block, "RawWScIn");
                if (name.Contains("shortconv.out_proj", StringComparison.OrdinalIgnoreCase)) return (null, block, "RawWScOut");
                // LFM2 short-conv depthwise kernel: F32, loaded via the float path
                // (ResolveFloatTarget maps it to WScConv). No raw field — it is always
                // dequantized into the float tensor, so match the block but no rawField.
                if (name.Contains("shortconv.conv.weight", StringComparison.OrdinalIgnoreCase)) return (null, block, null);

                if (name.Contains("ffn_gate", StringComparison.OrdinalIgnoreCase)) return (null, block, "RawWgate");
                if (name.Contains("ffn_up", StringComparison.OrdinalIgnoreCase)) return (null, block, "RawWup");
                if (name.Contains("ffn_down", StringComparison.OrdinalIgnoreCase)) return (null, block, "RawWf2");
            }
        }
        return (null, null, null);
    }

    public Tensor<float>? ResolveFloatTarget(string name)
    {
        if (name.EndsWith(".weight", StringComparison.OrdinalIgnoreCase)
            && name.Contains("token_embd", StringComparison.OrdinalIgnoreCase)
            && !name.Contains("token_embd_norm", StringComparison.OrdinalIgnoreCase)
            && !name.Contains("per_layer", StringComparison.OrdinalIgnoreCase)) return EmbeddingWeight;
        if (name.Contains("position_embd", StringComparison.OrdinalIgnoreCase)) return PositionEmbedding;
        if (name.Contains("token_types", StringComparison.OrdinalIgnoreCase)) return TokenTypeEmbedding;
        if (name.Contains("output_res_score", StringComparison.OrdinalIgnoreCase))
            return OutputResScore ??= new Tensor<float>(Config.HiddenDim);
        bool isBertLayerNorm = name.Contains("attn_output_norm", StringComparison.OrdinalIgnoreCase)
            || name.Contains("layer_output_norm", StringComparison.OrdinalIgnoreCase);
        if ((name.Contains("output_norm", StringComparison.OrdinalIgnoreCase)
            || name.Contains("token_embd_norm", StringComparison.OrdinalIgnoreCase))
            && !isBertLayerNorm)
        {
            if (name.Contains("bias", StringComparison.OrdinalIgnoreCase)) return FinalNormBias;
            return FinalNormWeight;
        }
        if (name.Equals("output.weight", StringComparison.OrdinalIgnoreCase) || name.Equals("lm_head.weight", StringComparison.OrdinalIgnoreCase)) return LmHeadWeight;

        var match = RegexGenerated.LayerIndexDotNDot.Match(name);
        int bIdx = -2;
        if (match.Success && int.TryParse(match.Groups[1].Value, out int storedIdx))
            bIdx = Config.MapStoredLayerIndexToPhysical(storedIdx);
        if (bIdx >= 0 && bIdx < Blocks.Length)
        {
            var b = Blocks[bIdx];
            // A leading dense block in a routed file has no router and no expert
            // planes: its ffn_* tensors are the ordinary gated FFN. Every MoE
            // branch below keys off this, not off IsMoE alone.
            bool moeLayer = IsMoE && !Config.IsDenseFfnLayer(bIdx);

            // SenseNova-Loop mHC routers (F32, one per attention/FFN sublayer).
            if (name.Contains("hc_attn_fn", StringComparison.OrdinalIgnoreCase) ||
                name.Contains("hc_ffn_fn", StringComparison.OrdinalIgnoreCase))
            {
                bool isAttn = name.Contains("hc_attn_fn", StringComparison.OrdinalIgnoreCase);
                if (name.Contains("bias", StringComparison.OrdinalIgnoreCase))
                {
                    int outDim = Config.MhcOutputDim;
                    return isAttn
                        ? (b.MhcAttnB ??= new Tensor<float>(outDim))
                        : (b.MhcFfnB ??= new Tensor<float>(outDim));
                }
                int inDim = Config.MhcInputDim;
                int outDimW = Config.MhcOutputDim;
                return isAttn
                    ? (b.MhcAttnW ??= new Tensor<float>(inDim, outDimW))
                    : (b.MhcFfnW ??= new Tensor<float>(inDim, outDimW));
            }

            // MTP head tensors are float-only (see ResolveTarget): eh_proj is read
            // as a matrix, the norms are vectors.
            if (name.Contains("nextn.", StringComparison.OrdinalIgnoreCase))
            {
                if (name.Contains("eh_proj", StringComparison.OrdinalIgnoreCase))
                    return b.MtpEhProj ??= new Tensor<float>(2 * Config.HiddenDim, Config.HiddenDim);
                if (name.Contains("enorm", StringComparison.OrdinalIgnoreCase))
                    return b.MtpEnorm ??= new Tensor<float>(Config.HiddenDim);
                if (name.Contains("hnorm", StringComparison.OrdinalIgnoreCase))
                    return b.MtpHnorm ??= new Tensor<float>(Config.HiddenDim);
                if (name.Contains("shared_head_norm", StringComparison.OrdinalIgnoreCase))
                    return b.MtpSharedHeadNorm ??= new Tensor<float>(Config.HiddenDim);
                return null;
            }

            if (Config.IsRecurrentLayer(bIdx) && !name.Contains("bias", StringComparison.OrdinalIgnoreCase))
            {
                // The alpha/beta projections are only 16-wide. Q8_0 matmul
                // kernels assume block-aligned output rows, so these always go
                // through the float path (they are a few KB per layer).
                if (name.Contains("ssm_alpha", StringComparison.OrdinalIgnoreCase))
                    return b.WAlpha ??= new Tensor<float>(Config.HiddenDim, Config.SsmTimeStepRank);
                if (name.Contains("ssm_beta", StringComparison.OrdinalIgnoreCase))
                    return b.WBeta ??= new Tensor<float>(Config.HiddenDim, Config.SsmTimeStepRank);
                if (name.Contains("ssm_out", StringComparison.OrdinalIgnoreCase)) return b.WOut;
                if (name.Contains("ssm_conv1d", StringComparison.OrdinalIgnoreCase))
                    return b.WConv ??= new Tensor<float>(Config.SsmConvKernel, Config.SsmConvDim);
                if (name.Contains("ssm_dt", StringComparison.OrdinalIgnoreCase))
                    return b.SsmDt ??= new Tensor<float>(Config.SsmTimeStepRank);
                if (name.Contains("ssm_norm", StringComparison.OrdinalIgnoreCase))
                    return b.SsmNorm ??= new Tensor<float>(Config.SsmValueHeadDim);
                if (name.Contains("ssm_a", StringComparison.OrdinalIgnoreCase))
                    return b.SsmA ??= new Tensor<float>(Config.SsmTimeStepRank);
                if (name.Contains("attn_qkv", StringComparison.OrdinalIgnoreCase)) return b.Wqkv;
                if (name.Contains("attn_gate", StringComparison.OrdinalIgnoreCase)) return b.WGate;
            }

            // Per-head attention gate on a full-attention layer (LFM3/ZONOS3).
            if (Config.HeadGatedAttention &&
                name.Contains("attn_gate", StringComparison.OrdinalIgnoreCase))
                return b.AttnGate ??= new Tensor<float>(Config.HiddenDim, Config.NumHeads);

            if (name.Contains("attn_res_score", StringComparison.OrdinalIgnoreCase))
                return b.AttnResScore ??= new Tensor<float>(Config.HiddenDim);
            if (name.Contains("ffn_res_score", StringComparison.OrdinalIgnoreCase))
                return b.FfnResScore ??= new Tensor<float>(Config.HiddenDim);

            // Qwen3.5's post_attention_norm is the pre-FFN norm, not Gemma-3's
            // post-attention norm applied before the residual add.
            if (Config.IsQwen35 && name.Contains("post_attention_norm", StringComparison.OrdinalIgnoreCase))
                return b.Norm2W;

            if (name.Contains("bias", StringComparison.OrdinalIgnoreCase))
            {
                bool isMoEBiasExp = moeLayer && (
                    name.Contains(".exps.", StringComparison.OrdinalIgnoreCase) ||
                    name.Contains("_exps", StringComparison.OrdinalIgnoreCase) ||
                    (name.Contains("ffn_gate", StringComparison.OrdinalIgnoreCase) && RegexGenerated.ExpertIndex.IsMatch(name)) ||
                    (name.Contains("ffn_up", StringComparison.OrdinalIgnoreCase) && RegexGenerated.ExpertIndex.IsMatch(name)) ||
                    (name.Contains("ffn_down", StringComparison.OrdinalIgnoreCase) && RegexGenerated.ExpertIndex.IsMatch(name)));
                if (isMoEBiasExp)
                {
                    var expMatch = RegexGenerated.ExpertIndex.Match(name);
                    if (expMatch.Success && int.TryParse(expMatch.Groups[1].Value, out int expIdx))
                    {
                        int expFfn = Config.ResolvedExpertFfnDim;
                        if (name.Contains("ffn_gate", StringComparison.OrdinalIgnoreCase))
                            return GetOrAdd(b.WgateExpBias, expIdx, () => new Tensor<float>(expFfn), v => b.WgateExpBias = v);
                        if (name.Contains("ffn_up", StringComparison.OrdinalIgnoreCase))
                            return GetOrAdd(b.WupExpBias, expIdx, () => new Tensor<float>(expFfn), v => b.WupExpBias = v);
                        if (name.Contains("ffn_down", StringComparison.OrdinalIgnoreCase))
                            return GetOrAdd(b.WdownExpBias, expIdx, () => new Tensor<float>(Config.HiddenDim), v => b.WdownExpBias = v);
                    }
                    return null;
                }
                if (moeLayer && name.Contains("ffn_gate", StringComparison.OrdinalIgnoreCase))
                    return b.WRouterBias ??= new Tensor<float>(Config.NumExperts);
                // DeepSeek V3's router selection bias: one float per expert, added
                // to the probabilities for the top-k choice only.
                if (moeLayer && name.Contains("exp_probs_b", StringComparison.OrdinalIgnoreCase))
                    return b.WRouterBias ??= new Tensor<float>(Config.NumExperts);
                if (name.Contains("attn_q", StringComparison.OrdinalIgnoreCase) || name.Contains("q_proj", StringComparison.OrdinalIgnoreCase)) return b.WqBias;
                if (name.Contains("attn_k", StringComparison.OrdinalIgnoreCase) || name.Contains("k_proj", StringComparison.OrdinalIgnoreCase)) return b.WkBias;
                if (name.Contains("attn_v", StringComparison.OrdinalIgnoreCase) || name.Contains("v_proj", StringComparison.OrdinalIgnoreCase)) return b.WvBias;
                if (name.Contains("attn_output_norm", StringComparison.OrdinalIgnoreCase)) return b.Norm1B ??= new Tensor<float>(Config.HiddenDim);
                if (name.Contains("layer_output_norm", StringComparison.OrdinalIgnoreCase)) return b.Norm2B ??= new Tensor<float>(Config.HiddenDim);
                if (name.Contains("attn_output", StringComparison.OrdinalIgnoreCase) || name.Contains("o_proj", StringComparison.OrdinalIgnoreCase)) return b.WoBias;
                if (name.Contains("attn_norm", StringComparison.OrdinalIgnoreCase) || name.Contains("input_layernorm", StringComparison.OrdinalIgnoreCase)) return b.Norm1B;
                if (name.Contains("ffn_norm", StringComparison.OrdinalIgnoreCase) || name.Contains("post_attention_layernorm", StringComparison.OrdinalIgnoreCase)) return b.Norm2B;
                if (name.Contains("ffn_gate", StringComparison.OrdinalIgnoreCase) || name.Contains("ffn_up", StringComparison.OrdinalIgnoreCase)) return b.Wf1Bias;
                if (name.Contains("ffn_down", StringComparison.OrdinalIgnoreCase)) return b.Wf2Bias;
            }
else
            {
                // LFM2 short-conv (no-attention) block weights
                if (name.Contains("shortconv.in_proj", StringComparison.OrdinalIgnoreCase))
                    return b.WScIn ??= new Tensor<float>(Config.HiddenDim, 3 * Config.HiddenDim);
                if (name.Contains("shortconv.out_proj", StringComparison.OrdinalIgnoreCase))
                    return b.WScOut ??= new Tensor<float>(Config.HiddenDim, Config.HiddenDim);
                if (name.Contains("shortconv.conv.weight", StringComparison.OrdinalIgnoreCase))
                    return b.WScConv ??= new Tensor<float>(Config.ShortConvCacheLength, Config.HiddenDim);

                if (name.Contains("post_attention_norm", StringComparison.OrdinalIgnoreCase))
                {
                    b.PostNorm1W ??= new Tensor<float>(Config.HiddenDim);
                    return b.PostNorm1W;
                }
                if (name.Contains("post_ffw_norm", StringComparison.OrdinalIgnoreCase))
                {
                    b.PostNorm2W ??= new Tensor<float>(Config.HiddenDim);
                    return b.PostNorm2W;
                }
                if (name.Contains("attn_q_norm", StringComparison.OrdinalIgnoreCase))
                {
                    if (Config.UsesFullAttnRes)
                        return b.AttnQScale ??= new Tensor<float>(
                            Config.HeadDimForLayer(bIdx), Config.NumHeads);
                    b.QNormW ??= new Tensor<float>(Config.HeadDimForLayer(bIdx));
                    return b.QNormW;
                }
                if (name.Contains("attn_k_norm", StringComparison.OrdinalIgnoreCase))
                {
                    b.KNormW ??= new Tensor<float>(Config.HeadDimForLayer(bIdx));
                    return b.KNormW;
                }
                // Gemma-4 per-layer-embedding block tensors. The per-layer norm is a
                // weighted RMSNorm over the hidden dim; like the gemma post-norms it is
                // allocated here and kept resident across streaming frees.
                if (Config.HasPerLayerEmbeddings)
                {
                    if (name.Contains("inp_gate", StringComparison.OrdinalIgnoreCase))
                    {
                        b.PerLayerInpGate ??= new Tensor<float>(Config.HiddenDim, Config.PerLayerEmbdDim);
                        return b.PerLayerInpGate;
                    }
                    if (name.Contains(".proj.weight", StringComparison.OrdinalIgnoreCase))
                    {
                        b.PerLayerProj ??= new Tensor<float>(Config.PerLayerEmbdDim, Config.HiddenDim);
                        return b.PerLayerProj;
                    }
                    if (name.Contains("layer_output_scale", StringComparison.OrdinalIgnoreCase))
                    {
                        b.OutScale ??= new Tensor<float>(1);
                        return b.OutScale;
                    }
                    if (name.Contains("post_norm", StringComparison.OrdinalIgnoreCase))
                    {
                        b.PerLayerPostNorm ??= new Tensor<float>(Config.HiddenDim);
                        return b.PerLayerPostNorm;
                    }
                }
                // MLA: kv_a compresses into the K slot, kv_b expands into the V
                // slot, and the latent norm is its own vector. Matched before the
                // attn_k/attn_v substring checks, which both names would hit.
                if (name.Contains("attn_kv_a_norm", StringComparison.OrdinalIgnoreCase))
                {
                    b.KvANormW ??= new Tensor<float>(Config.KvLoraRank);
                    return b.KvANormW;
                }
                if (name.Contains("attn_kv_a_mqa", StringComparison.OrdinalIgnoreCase)) return b.Wk;
                if (name.Contains("attn_kv_b", StringComparison.OrdinalIgnoreCase)) return b.Wv;
                if (name.Contains("attn_q", StringComparison.OrdinalIgnoreCase) || name.Contains("q_proj", StringComparison.OrdinalIgnoreCase)) return b.Wq;
                if (name.Contains("attn_k", StringComparison.OrdinalIgnoreCase) || name.Contains("k_proj", StringComparison.OrdinalIgnoreCase)) return b.Wk;
                if (name.Contains("attn_v", StringComparison.OrdinalIgnoreCase) || name.Contains("v_proj", StringComparison.OrdinalIgnoreCase)) return b.Wv;
                if (name.Contains("attn_output_norm", StringComparison.OrdinalIgnoreCase)) return b.Norm1W ??= new Tensor<float>(Config.HiddenDim);
                if (name.Contains("layer_output_norm", StringComparison.OrdinalIgnoreCase)) return b.Norm2W ??= new Tensor<float>(Config.HiddenDim);
                if (name.Contains("attn_output", StringComparison.OrdinalIgnoreCase) || name.Contains("o_proj", StringComparison.OrdinalIgnoreCase)) return b.Wo;
                if (name.Contains("attn_norm", StringComparison.OrdinalIgnoreCase) || name.Contains("input_layernorm", StringComparison.OrdinalIgnoreCase)) return b.Norm1W;
                if (name.Contains("ffn_norm", StringComparison.OrdinalIgnoreCase) || name.Contains("post_attention_layernorm", StringComparison.OrdinalIgnoreCase)) return b.Norm2W;

                // MoE shared expert. "_shexp" is matched on its own, never gated on
                // HasSharedExpert: if the file carries *_shexp tensors but its metadata
                // lacks expert_shared_feed_forward_length, letting these fall through
                // sent them to the router branch below, where ffn_gate_inp_shexp (rank 1,
                // [HiddenDim]) overwrote the real [HiddenDim, NumExperts] router. The
                // symptom was the router reporting "weightElements=2048, expected=122880"
                // at the first forward, and which tensor won depended on file order.
                if (moeLayer && name.Contains("_shexp", StringComparison.OrdinalIgnoreCase))
                {
                    if (name.Contains("gate_inp", StringComparison.OrdinalIgnoreCase))
                        return b.SharedGateInp ??= new Tensor<float>(Config.HiddenDim);
                    int sharedFfn = Config.ResolvedSharedFfnDim;
                    if (name.Contains("ffn_gate", StringComparison.OrdinalIgnoreCase))
                        return b.WSharedGate ??= new Tensor<float>(Config.HiddenDim, sharedFfn);
                    if (name.Contains("ffn_up", StringComparison.OrdinalIgnoreCase))
                        return b.WSharedUp ??= new Tensor<float>(Config.HiddenDim, sharedFfn);
                    if (name.Contains("ffn_down", StringComparison.OrdinalIgnoreCase))
                        return b.WSharedDown ??= new Tensor<float>(sharedFfn, Config.HiddenDim);
                    return null;
                }

                bool isMoEExpW = moeLayer && (
                    name.Contains(".exps.", StringComparison.OrdinalIgnoreCase) ||
                    name.Contains("_exps", StringComparison.OrdinalIgnoreCase) ||
                    (name.Contains("ffn_gate", StringComparison.OrdinalIgnoreCase) && RegexGenerated.ExpertIndex.IsMatch(name)) ||
                    (name.Contains("ffn_up", StringComparison.OrdinalIgnoreCase) && RegexGenerated.ExpertIndex.IsMatch(name)) ||
                    (name.Contains("ffn_down", StringComparison.OrdinalIgnoreCase) && RegexGenerated.ExpertIndex.IsMatch(name)));
                if (isMoEExpW)
                {
                    var expMatch = RegexGenerated.ExpertIndex.Match(name);
                    if (expMatch.Success && int.TryParse(expMatch.Groups[1].Value, out int expIdx))
                    {
                        // Routed experts use the expert FFN width, which is narrower
                        // than Config.FfnDim on models that also have a shared expert.
                        int expFfn = Config.ResolvedExpertFfnDim;
                        if (name.Contains("ffn_gate", StringComparison.OrdinalIgnoreCase))
                            return GetOrAdd(b.WgateExp, expIdx, () => new Tensor<float>(Config.HiddenDim, expFfn), v => b.WgateExp = v);
                        if (name.Contains("ffn_up", StringComparison.OrdinalIgnoreCase))
                            return GetOrAdd(b.WupExp, expIdx, () => new Tensor<float>(Config.HiddenDim, expFfn), v => b.WupExp = v);
                        if (name.Contains("ffn_down", StringComparison.OrdinalIgnoreCase))
                            return GetOrAdd(b.WdownExp, expIdx, () => new Tensor<float>(expFfn, Config.HiddenDim), v => b.WdownExp = v);
                    }
                    return null;
                }

                // The router. "_shexp" is excluded explicitly: ffn_gate_inp_shexp also
                // contains "ffn_gate", and WRouter is ??=, so an unfiltered match lets
                // the shared gate silently replace the real router.
                if (moeLayer
                    && name.Contains("ffn_gate", StringComparison.OrdinalIgnoreCase)
                    && !name.Contains("_shexp", StringComparison.OrdinalIgnoreCase))
                    return b.WRouter ??= new Tensor<float>(Config.HiddenDim, Config.NumExperts);

                if (name.Contains("ffn_gate", StringComparison.OrdinalIgnoreCase) || name.Contains("ffn_up", StringComparison.OrdinalIgnoreCase))
                {
                    // Full float loads allocate Wf1 up front. Inference loads (quantized-resident,
                    // streaming) only need it when gate/up arrive without raw bytes: both loaders store
                    // a tensor's raw bytes before resolving its float target, and a block holding them
                    // runs its gated layer from those and never reads the floats.
                    if (b.Wf1 is null && (b.RawWgate is not null || b.RawWup is not null))
                        return null;
                    b.Wf1 ??= new Tensor<float>(Config.HiddenDim, 2 * Config.FfnDim);
                    return b.Wf1;
                }
                if (name.Contains("ffn_down", StringComparison.OrdinalIgnoreCase)) return b.Wf2;
            }
        }
        return null;
    }

    /// <summary>Gets or creates a per-expert float tensor in the shared dictionary.</summary>
    private static Tensor<float> GetOrAdd(
        Dictionary<int, Tensor<float>>? dict, int key,
        Func<Tensor<float>> factory,
        Action<Dictionary<int, Tensor<float>>> store)
    {
        if (dict is not null && dict.TryGetValue(key, out var existing))
            return existing;
        var value = factory();
        dict ??= [];
        dict[key] = value;
        store(dict);
        return value;
    }

    public static void SetRawField(BlockWeights block, string field, byte[] data, QuantDType dtype)
    {
        if (field.StartsWith("RawWgateExp_", StringComparison.Ordinal) &&
            int.TryParse(field.AsSpan(12), out int gateExp))
        {
            block.RawWgateExp ??= [];
            block.RawWgateExp[gateExp] = data;
            block.QuantDtypeWgateExp ??= [];
            block.QuantDtypeWgateExp[gateExp] = dtype;
            return;
        }
        if (field.StartsWith("RawWupExp_", StringComparison.Ordinal) &&
            int.TryParse(field.AsSpan(10), out int upExp))
        {
            block.RawWupExp ??= [];
            block.RawWupExp[upExp] = data;
            block.QuantDtypeWupExp ??= [];
            block.QuantDtypeWupExp[upExp] = dtype;
            return;
        }
        if (field.StartsWith("RawWdownExp_", StringComparison.Ordinal) &&
            int.TryParse(field.AsSpan(12), out int downExp))
        {
            block.RawWdownExp ??= [];
            block.RawWdownExp[downExp] = data;
            block.QuantDtypeWdownExp ??= [];
            block.QuantDtypeWdownExp[downExp] = dtype;
            return;
        }

        switch (field)
        {
            case "RawWq": block.RawWq = data; block.QuantDtypeWq = dtype; break;
            case "RawWk": block.RawWk = data; block.QuantDtypeWk = dtype; break;
            case "RawWv": block.RawWv = data; block.QuantDtypeWv = dtype; break;
            case "RawWo": block.RawWo = data; block.QuantDtypeWo = dtype; break;
            case "RawWgate": block.RawWgate = data; block.QuantDtypeWgate = dtype; break;
            case "RawWup": block.RawWup = data; block.QuantDtypeWup = dtype; break;
            case "RawWf1": block.RawWf1 = data; block.QuantDtypeWf1 = dtype; break;
            case "RawWf2": block.RawWf2 = data; block.QuantDtypeWf2 = dtype; break;
            case "RawWLatentDown": block.RawWLatentDown = data; block.QuantDtypeWLatentDown = dtype; break;
            case "RawWLatentUp": block.RawWLatentUp = data; block.QuantDtypeWLatentUp = dtype; break;
            case "RawWScIn": block.RawWScIn = data; block.QuantDtypeWScIn = dtype; break;
            case "RawWScOut": block.RawWScOut = data; block.QuantDtypeWScOut = dtype; break;
            case "RawWqkvFull": block.RawWqkvFull = data; block.QuantDtypeWqkv = dtype; break;
            case "RawWGate": block.RawWGate = data; block.QuantDtypeWGate = dtype; break;
            case "RawWAlpha": block.RawWAlpha = data; block.QuantDtypeWAlpha = dtype; break;
            case "RawWBeta": block.RawWBeta = data; block.QuantDtypeWBeta = dtype; break;
            case "RawWOut": block.RawWOut = data; block.QuantDtypeWOut = dtype; break;
            case "RawRouter": block.RawRouter = data; block.QuantDtypeRouter = dtype; break;
            case "RawWSharedGate": block.RawWSharedGate = data; block.QuantDtypeSharedGate = dtype; break;
            case "RawWSharedUp": block.RawWSharedUp = data; block.QuantDtypeSharedUp = dtype; break;
            case "RawWSharedDown": block.RawWSharedDown = data; block.QuantDtypeSharedDown = dtype; break;
            case "RawWSharedGateInp": block.RawWSharedGateInp = data; break;
        }
    }

    /// <summary>Records tensor metadata in the block's <see cref="BlockWeights.TensorMeta"/>
    /// dictionary (field → {offset, size, dtype}) without loading data.</summary>
    public static void SetTensorMeta(BlockWeights block, string field, long offset, int size, QuantDType dtype)
    {
        block.TensorMeta[field] = new TensorMeta(offset, size, dtype);
    }

    /// <summary>
    /// Returns the distinct quantization dtypes used across all weight tensors.
    /// A tensor stored as plain floats contributes <see cref="QuantDType.F32"/>;
    /// quantized tensors contribute their storage dtype. The result is sorted by
    /// enum value and omits nothing (an all-float model returns <c>[F32]</c>).
    /// Works for full, cached, and streaming weights alike: block dtype fields,
    /// expert dtype dictionaries, and the metadata-driven <see cref="BlockWeights.TensorMeta"/>
    /// are all consulted, so it remains correct even while layers are unloaded.
    /// </summary>
    public QuantDType[] GetUsedQuantizations()
    {
        var seen = new HashSet<QuantDType>();
        Add(seen, RawEmbeddingDtype, EmbeddingWeight is not null);
        Add(seen, RawLmHeadDtype, HasLmHead);
        Add(seen, null, PositionEmbedding is not null);

        foreach (var block in Blocks)
        {
            // Per-tensor: prefer the recorded quant dtype; fall back to F32 when only floats are resident.
            Add(seen, block.QuantDtypeWq,   block.Wq   is not null);
            Add(seen, block.QuantDtypeWk,   block.Wk   is not null);
            Add(seen, block.QuantDtypeWv,   block.Wv   is not null);
            Add(seen, block.QuantDtypeWo,   block.Wo   is not null);
            Add(seen, block.QuantDtypeWgate, block.RawWgate is not null);
            Add(seen, block.QuantDtypeWup,  block.RawWup  is not null);
            Add(seen, block.QuantDtypeWf1,  block.Wf1  is not null);
            Add(seen, block.QuantDtypeWf2,  block.Wf2  is not null);
            Add(seen, block.QuantDtypeWScIn,  block.WScIn  is not null);
            Add(seen, block.QuantDtypeWScOut, block.WScOut is not null);
            Add(seen, null, block.WScConv is not null);
            Add(seen, block.QuantDtypeWqkv, block.Wqkv is not null);
            Add(seen, block.QuantDtypeWGate, block.WGate is not null);
            Add(seen, block.QuantDtypeWAlpha, block.WAlpha is not null);
            Add(seen, block.QuantDtypeWBeta, block.WBeta is not null);
            Add(seen, block.QuantDtypeWOut, block.WOut is not null);
            Add(seen, null, block.WConv is not null);
            Add(seen, null, block.SsmA is not null);
            Add(seen, null, block.SsmDt is not null);
            Add(seen, null, block.SsmNorm is not null);
            Add(seen, block.QuantDtypeRouter, block.RawRouter is not null);
            Add(seen, block.QuantDtypeSharedGate, block.RawWSharedGate is not null);
            Add(seen, block.QuantDtypeSharedUp, block.RawWSharedUp is not null);
            Add(seen, block.QuantDtypeSharedDown, block.RawWSharedDown is not null);

            if (block.QuantDtypeWgateExp is { } gateExp)
                foreach (var (_, d) in gateExp) seen.Add(d);
            if (block.QuantDtypeWupExp is { } upExp)
                foreach (var (_, d) in upExp) seen.Add(d);
            if (block.QuantDtypeWdownExp is { } downExp)
                foreach (var (_, d) in downExp) seen.Add(d);

            foreach (var meta in block.TensorMeta.Values)
                seen.Add(meta.Dtype);
        }

        return [.. seen.OrderBy(d => d)];
    }

    private static void Add(HashSet<QuantDType> seen, QuantDType? quant, bool hasFloat)
    {
        if (quant is { } q) seen.Add(q);
        else if (hasFloat) seen.Add(QuantDType.F32);
    }

    public sealed class BlockWeights : IDisposable
    {
        /// <summary>
        /// Zero-based index of this block within the model. Used by the
        /// attention layer to pick the per-layer RoPE base (sliding-window
        /// models such as Gemma-3 use a different theta for windowed layers).
        /// </summary>
        public int LayerIndex { get; init; }

        // MTP (multi-token prediction / NextN) draft-head tensors on the MTP
        // block. The block's own attention and FFN planes bind through the normal
        // fields; these are the head's mode-mixing tensors. Kept float: eh_proj
        // is read as a matrix, the norms are vectors.
        public Tensor<float>? MtpEhProj { get; set; }
        public Tensor<float>? MtpEnorm { get; set; }
        public Tensor<float>? MtpHnorm { get; set; }
        public Tensor<float>? MtpSharedHeadNorm { get; set; }

        // Attention float tensors (nullable — Full mode populates all; Cached mode populates on demand)
        public Tensor<float>? Wq { get; set; }
        public Tensor<float>? Wk { get; set; }
        public Tensor<float>? Wv { get; set; }
        public Tensor<float>? Wo { get; set; }
        public Tensor<float>? WqBias { get; set; }
        public Tensor<float>? WkBias { get; set; }
        public Tensor<float>? WvBias { get; set; }
        public Tensor<float>? WoBias { get; set; }

        // FFN float tensors
        public Tensor<float>? Wf1 { get; set; }
        public Tensor<float>? Wf2 { get; set; }
        public Tensor<float>? Wf1Bias { get; set; }
        public Tensor<float>? Wf2Bias { get; set; }

        // Norm float tensors
        public Tensor<float>? Norm1W { get; set; }
        public Tensor<float>? Norm1B { get; set; }
        public Tensor<float>? Norm2W { get; set; }
        public Tensor<float>? Norm2B { get; set; }

        // Per-head Q/K normalization (Qwen3)
        public Tensor<float>? QNormW { get; set; }
        public Tensor<float>? KNormW { get; set; }

        /// <summary>
        /// MLA's latent norm (attn_kv_a_norm), [KvLoraRank]. Set only for
        /// Multi-head Latent Attention models; the projections themselves ride
        /// in <see cref="Wk"/> (kv_a) and <see cref="Wv"/> (kv_b).
        /// </summary>
        public Tensor<float>? KvANormW { get; set; }

        // Post-attention and post-FFN norms (Gemma-3)
        public Tensor<float>? PostNorm1W { get; set; }
        public Tensor<float>? PostNorm2W { get; set; }

        // Gemma-4 per-layer embeddings (PLE) block tensors.
        public Tensor<float>? PerLayerInpGate { get; set; }   // [HiddenDim, PerLayerEmbdDim]
        public Tensor<float>? PerLayerProj { get; set; }      // [PerLayerEmbdDim, HiddenDim]
        public Tensor<float>? PerLayerPostNorm { get; set; }  // [HiddenDim]
        public Tensor<float>? OutScale { get; set; }          // [1] layer output scale

        // Full AttnRes route queries for this layer (zonos3).
        public Tensor<float>? AttnResScore { get; set; }       // [HiddenDim]
        public Tensor<float>? FfnResScore { get; set; }        // [HiddenDim]

        /// <summary>Per-head Q scale for ZONOS3's weightless QK norm: [headDim, heads].</summary>
        public Tensor<float>? AttnQScale { get; set; }
        // LFM2 short-conv (no-attention) float tensors
        public Tensor<float>? WScIn { get; set; }   // [HiddenDim, 3*HiddenDim]
        public Tensor<float>? WScOut { get; set; }  // [HiddenDim, HiddenDim]
        public Tensor<float>? WScConv { get; set; } // [ShortConvCacheLength, HiddenDim] (F32 conv kernel)

        // Qwen3.5 Gated DeltaNet float tensors
        public Tensor<float>? Wqkv { get; set; }    // [HiddenDim, SsmConvDim]
        public Tensor<float>? WGate { get; set; }   // [HiddenDim, SsmValueDim]
        public Tensor<float>? AttnGate { get; set; } // LFM3 per-head gate [HiddenDim, NumHeads]
        public Tensor<float>? WAlpha { get; set; }  // [HiddenDim, SsmTimeStepRank]
        public Tensor<float>? WBeta { get; set; }   // [HiddenDim, SsmTimeStepRank]
        public Tensor<float>? WOut { get; set; }    // [SsmValueDim, HiddenDim]
        public Tensor<float>? WConv { get; set; }   // [SsmConvKernel, SsmConvDim]
        public Tensor<float>? SsmA { get; set; }    // [SsmTimeStepRank]
        public Tensor<float>? SsmDt { get; set; }   // [SsmTimeStepRank]
        public Tensor<float>? SsmNorm { get; set; } // [SsmValueHeadDim]

        // SenseNova-Loop mHC routers. Stored in SharpMind's [in, out] layout;
        // MhcRouter transposes to output-major rows once when the block is built.
        public Tensor<float>? MhcAttnW { get; set; } // [MhcStreams*HiddenDim, MhcOutputDim]
        public Tensor<float>? MhcAttnB { get; set; } // [MhcOutputDim]
        public Tensor<float>? MhcFfnW { get; set; }  // [MhcStreams*HiddenDim, MhcOutputDim]
        public Tensor<float>? MhcFfnB { get; set; }  // [MhcOutputDim]

        // Quantized data (byte arrays)
        public byte[]? RawWq { get; set; }
        public byte[]? RawWk { get; set; }
        public byte[]? RawWv { get; set; }
        public byte[]? RawWo { get; set; }
        public byte[]? RawWgate { get; set; }
        public byte[]? RawWup { get; set; }
        public byte[]? RawWf1 { get; set; }
        public byte[]? RawWf2 { get; set; }

        // Latent bottleneck around a routed MoE (ZONOS3-style)
        public byte[]? RawWLatentDown { get; set; }
        public byte[]? RawWLatentUp { get; set; }
        public Tensor<float>? WLatentDown { get; set; }
        public Tensor<float>? WLatentUp { get; set; }
        public QuantDType? QuantDtypeWLatentDown { get; set; }
        public QuantDType? QuantDtypeWLatentUp { get; set; }

        // LFM2 short-conv (no-attention) quantized projections
        public byte[]? RawWScIn { get; set; }
        public byte[]? RawWScOut { get; set; }

        // Qwen3.5 Gated DeltaNet quantized projections
        public byte[]? RawWqkvFull { get; set; }
        public byte[]? RawWGate { get; set; }
        public byte[]? RawWAlpha { get; set; }
        public byte[]? RawWBeta { get; set; }
        public byte[]? RawWOut { get; set; }

        // MoE expert quantized data
        public Dictionary<int, byte[]>? RawWgateExp { get; set; }
        public Dictionary<int, byte[]>? RawWupExp { get; set; }
        public Dictionary<int, byte[]>? RawWdownExp { get; set; }
        public byte[]? RawRouter { get; set; }

        // MoE float tensors (populated for F32/F16 training exports, mirroring
        // the shared-tensor round trip used by dense/gated FFNs)
        public Tensor<float>? WRouter { get; set; }
        public Tensor<float>? WRouterBias { get; set; }
        public Dictionary<int, Tensor<float>>? WgateExp { get; set; }
        public Dictionary<int, Tensor<float>>? WgateExpBias { get; set; }
        public Dictionary<int, Tensor<float>>? WupExp { get; set; }
        public Dictionary<int, Tensor<float>>? WupExpBias { get; set; }
        public Dictionary<int, Tensor<float>>? WdownExp { get; set; }
        public Dictionary<int, Tensor<float>>? WdownExpBias { get; set; }

        // MoE shared expert (Qwen1.5-MoE "*_shexp" tensors). These run on every
        // token alongside the top-k routed experts.
        public byte[]? RawWSharedGate { get; set; }
        public byte[]? RawWSharedUp { get; set; }
        public byte[]? RawWSharedDown { get; set; }
        public byte[]? RawWSharedGateInp { get; set; }
        public Tensor<float>? WSharedGate { get; set; }
        public Tensor<float>? WSharedGateBias { get; set; }
        public Tensor<float>? WSharedUp { get; set; }
        public Tensor<float>? WSharedUpBias { get; set; }
        public Tensor<float>? WSharedDown { get; set; }
        public Tensor<float>? WSharedDownBias { get; set; }
        public Tensor<float>? SharedGateInp { get; set; }

        // Per-tensor quantization dtype
        public QuantDType? QuantDtypeWq { get; set; }
        public QuantDType? QuantDtypeWk { get; set; }
        public QuantDType? QuantDtypeWv { get; set; }
        public QuantDType? QuantDtypeWo { get; set; }
        public QuantDType? QuantDtypeWgate { get; set; }
        public QuantDType? QuantDtypeWup { get; set; }
        public QuantDType? QuantDtypeWf1 { get; set; }
        public QuantDType? QuantDtypeWf2 { get; set; }
        public QuantDType? QuantDtypeWScIn { get; set; }
        public QuantDType? QuantDtypeWScOut { get; set; }
        public QuantDType? QuantDtypeWqkv { get; set; }
        public QuantDType? QuantDtypeWGate { get; set; }
        public QuantDType? QuantDtypeWAlpha { get; set; }
        public QuantDType? QuantDtypeWBeta { get; set; }
        public QuantDType? QuantDtypeWOut { get; set; }
        public Dictionary<int, QuantDType>? QuantDtypeWgateExp { get; set; }
        public Dictionary<int, QuantDType>? QuantDtypeWupExp { get; set; }
        public Dictionary<int, QuantDType>? QuantDtypeWdownExp { get; set; }
        public QuantDType? QuantDtypeRouter { get; set; }
        public QuantDType? QuantDtypeSharedGate { get; set; }
        public QuantDType? QuantDtypeSharedUp { get; set; }
        public QuantDType? QuantDtypeSharedDown { get; set; }

        // Tensor metadata (offset, size, dtype) populated by IModelLoader.PreInit
        public Dictionary<string, TensorMeta> TensorMeta { get; } = [];

        /// <summary>Allocates pooled raw buffers on behalf of this block; wired by the
        /// streaming weights so layer-derived buffers (the fused gate+up FFN payload, MoE
        /// expert planes) also round-trip through the reuse pool. Null in full-resident mode,
        /// where weights load once and there is nothing to recycle.</summary>
        internal Func<int, byte[]>? BufferAllocator { get; set; }

        /// <summary>Raw buffers a layer derived from pooled inputs and registered so
        /// <see cref="FreeLayer"/> can hand them back to the pool instead of the GC.</summary>
        private List<byte[]>? _ownedPooled;

        /// <summary>
        /// Borrows a raw buffer for a layer-derived value (the GatedFfn fused gate+up array).
        /// When the streaming pool is wired the buffer is registered as owned so
        /// <see cref="CaptureOwnedBuffers"/> returns it for pooling at unload; otherwise it is
        /// a plain allocation (full-resident managers load once per run).
        /// </summary>
        internal byte[] AllocateBlockBuffer(int size)
        {
            if (BufferAllocator is null) return new byte[size];
            byte[] buf = BufferAllocator(size);
            _ownedPooled ??= [];
            _ownedPooled.Add(buf);
            return buf;
        }

        /// <summary>Returns the registered layer-derived buffers and detaches them so an
        /// unload can return them to the pool.</summary>
        internal List<byte[]>? CaptureOwnedBuffers()
        {
            var owned = _ownedPooled;
            _ownedPooled = null;
            return owned;
        }

        /// <summary>Total bytes of raw + derived buffers currently attached to this block.
        /// Streaming uses it to size the pool budget to the resident working set.</summary>
        internal long AttachedRawBytes()
        {
            long sum = 0;
            foreach (byte[] b in CaptureRawBuffers()) sum += b.Length;
            if (_ownedPooled is not null)
                foreach (byte[] b in _ownedPooled) sum += b.Length;
            return sum;
        }

        /// <summary>
        /// True when this block's large weight payload is resident — raw quantized
        /// buffers, 2D float weights, or MoE expert planes. Small tensors the built
        /// layers keep by reference (biases, norms, the F32 short-conv kernel) do not
        /// count, so short-conv-only layers are unloaded and reloaded like any other.
        /// </summary>
        internal bool HasAttachedWeights()
        {
            if (AttachedRawBytes() > 0) return true;
            return Wq is not null || Wk is not null || Wv is not null || Wo is not null
                || Wf1 is not null || Wf2 is not null
                || WScIn is not null || WScOut is not null
                || Wqkv is not null || WGate is not null || WAlpha is not null || WBeta is not null || WOut is not null
                || WRouter is not null
                || WSharedGate is not null || WSharedUp is not null || WSharedDown is not null
                || WGateExpHasValues(WgateExp) || WGateExpHasValues(WupExp) || WGateExpHasValues(WdownExp);
        }

        private static bool WGateExpHasValues(Dictionary<int, Tensor<float>>? dict)
            => dict is { Count: > 0 };

        public BlockWeights() { }

        /// <summary>
        /// Snapshots every raw quantized byte[] currently attached to this block (attention,
        /// FFN, short-conv, router, shared expert, per-expert dictionaries). Streaming uses
        /// this before <see cref="ReleaseLayerData"/> nulls the fields so the arrays can be
        /// returned to the buffer pool instead of dropped for the GC.
        /// </summary>
        public IEnumerable<byte[]> CaptureRawBuffers()
        {
            if (RawWq is not null) yield return RawWq;
            if (RawWk is not null) yield return RawWk;
            if (RawWv is not null) yield return RawWv;
            if (RawWo is not null) yield return RawWo;
            if (RawWgate is not null) yield return RawWgate;
            if (RawWup is not null) yield return RawWup;
            if (RawWf1 is not null) yield return RawWf1;
            if (RawWf2 is not null) yield return RawWf2;
            if (RawWLatentDown is not null) yield return RawWLatentDown;
            if (RawWLatentUp is not null) yield return RawWLatentUp;
            if (RawWScIn is not null) yield return RawWScIn;
            if (RawWScOut is not null) yield return RawWScOut;
            if (RawWqkvFull is not null) yield return RawWqkvFull;
            if (RawWGate is not null) yield return RawWGate;
            if (RawWAlpha is not null) yield return RawWAlpha;
            if (RawWBeta is not null) yield return RawWBeta;
            if (RawWOut is not null) yield return RawWOut;
            if (RawRouter is not null) yield return RawRouter;
            if (RawWSharedGate is not null) yield return RawWSharedGate;
            if (RawWSharedUp is not null) yield return RawWSharedUp;
            if (RawWSharedDown is not null) yield return RawWSharedDown;
            if (RawWSharedGateInp is not null) yield return RawWSharedGateInp;
            if (RawWgateExp is not null)
                foreach (var buf in RawWgateExp.Values) if (buf is not null) yield return buf;
            if (RawWupExp is not null)
                foreach (var buf in RawWupExp.Values) if (buf is not null) yield return buf;
            if (RawWdownExp is not null)
                foreach (var buf in RawWdownExp.Values) if (buf is not null) yield return buf;
        }

        /// <summary>
        /// Set by <see cref="TransformerWeights.ReleaseRawAfterRepack"/>. When true, a
        /// layer that fully repacked a tensor may drop this block's raw reference.
        /// Streaming never sets it: its block fields are snapshotted at unload and
        /// returned to the buffer pool, so dropping them here would leak pooled buffers.
        /// </summary>
        internal bool CanReleaseRawAfterRepack { get; set; }

        /// <summary>True after this block dropped at least one raw tensor to a repack.</summary>
        internal bool RawWasReleased { get; private set; }

        /// <summary>
        /// Drops the block's reference to <paramref name="raw"/> after a complete wide
        /// repack. Only the field (or expert-dictionary entry) holding that exact array
        /// is cleared; a shared array stays alive through the other layer that holds it.
        /// </summary>
        internal void ReleaseRawSource(byte[] raw)
        {
            if (!CanReleaseRawAfterRepack || BufferAllocator is not null) return;

            bool released = false;
            if (ReferenceEquals(RawWq, raw)) { RawWq = null; released = true; }
            if (ReferenceEquals(RawWk, raw)) { RawWk = null; released = true; }
            if (ReferenceEquals(RawWv, raw)) { RawWv = null; released = true; }
            if (ReferenceEquals(RawWo, raw)) { RawWo = null; released = true; }
            if (ReferenceEquals(RawWgate, raw)) { RawWgate = null; released = true; }
            if (ReferenceEquals(RawWup, raw)) { RawWup = null; released = true; }
            if (ReferenceEquals(RawWf1, raw)) { RawWf1 = null; released = true; }
            if (ReferenceEquals(RawWf2, raw)) { RawWf2 = null; released = true; }
            if (ReferenceEquals(RawWLatentDown, raw)) { RawWLatentDown = null; released = true; }
            if (ReferenceEquals(RawWLatentUp, raw)) { RawWLatentUp = null; released = true; }
            if (ReferenceEquals(RawWScIn, raw)) { RawWScIn = null; released = true; }
            if (ReferenceEquals(RawWScOut, raw)) { RawWScOut = null; released = true; }
            if (ReferenceEquals(RawWqkvFull, raw)) { RawWqkvFull = null; released = true; }
            if (ReferenceEquals(RawWGate, raw)) { RawWGate = null; released = true; }
            if (ReferenceEquals(RawWAlpha, raw)) { RawWAlpha = null; released = true; }
            if (ReferenceEquals(RawWBeta, raw)) { RawWBeta = null; released = true; }
            if (ReferenceEquals(RawWOut, raw)) { RawWOut = null; released = true; }
            if (ReferenceEquals(RawRouter, raw)) { RawRouter = null; released = true; }
            if (ReferenceEquals(RawWSharedGate, raw)) { RawWSharedGate = null; released = true; }
            if (ReferenceEquals(RawWSharedUp, raw)) { RawWSharedUp = null; released = true; }
            if (ReferenceEquals(RawWSharedDown, raw)) { RawWSharedDown = null; released = true; }
            if (ReferenceEquals(RawWSharedGateInp, raw)) { RawWSharedGateInp = null; released = true; }

            released |= RemoveRawReference(RawWgateExp, raw);
            released |= RemoveRawReference(RawWupExp, raw);
            released |= RemoveRawReference(RawWdownExp, raw);

            if (released) RawWasReleased = true;
        }

        private static bool RemoveRawReference(Dictionary<int, byte[]>? raw, byte[] source)
        {
            if (raw is null || raw.Count == 0) return false;

            List<int>? remove = null;
            foreach (var (key, value) in raw)
                if (ReferenceEquals(value, source)) (remove ??= []).Add(key);

            if (remove is null) return false;
            foreach (int key in remove) raw.Remove(key);
            return true;
        }

        public BlockWeights(
            Tensor<float> wq, Tensor<float> wk, Tensor<float> wv, Tensor<float> wo,
            Tensor<float> wqB, Tensor<float> wkB, Tensor<float> wvB, Tensor<float> woB,
            Tensor<float> wf1, Tensor<float> wf2, Tensor<float> wf1B, Tensor<float> wf2B,
            Tensor<float> n1w, Tensor<float>? n1b, Tensor<float> n2w, Tensor<float>? n2b,
            Tensor<float>? qNorm, Tensor<float>? kNorm,
            Tensor<float>? postNorm1W = null, Tensor<float>? postNorm2W = null,
            Tensor<float>? perLayerInpGate = null, Tensor<float>? perLayerProj = null,
            Tensor<float>? perLayerPostNorm = null, Tensor<float>? outScale = null)
        {
            Wq = wq; Wk = wk; Wv = wv; Wo = wo;
            WqBias = wqB; WkBias = wkB; WvBias = wvB; WoBias = woB;
            Wf1 = wf1; Wf2 = wf2; Wf1Bias = wf1B; Wf2Bias = wf2B;
            Norm1W = n1w; Norm1B = n1b; Norm2W = n2w; Norm2B = n2b;
            QNormW = qNorm; KNormW = kNorm;
            PostNorm1W = postNorm1W; PostNorm2W = postNorm2W;
            PerLayerInpGate = perLayerInpGate; PerLayerProj = perLayerProj;
            PerLayerPostNorm = perLayerPostNorm; OutScale = outScale;
        }

        public void Dispose()
        {
            Wq?.Dispose(); Wk?.Dispose(); Wv?.Dispose(); Wo?.Dispose();
            WqBias?.Dispose(); WkBias?.Dispose(); WvBias?.Dispose(); WoBias?.Dispose();
            Wf1?.Dispose(); Wf2?.Dispose(); Wf1Bias?.Dispose(); Wf2Bias?.Dispose();
            WLatentDown?.Dispose(); WLatentUp?.Dispose();
            Norm1W?.Dispose(); Norm1B?.Dispose(); Norm2W?.Dispose(); Norm2B?.Dispose();
            QNormW?.Dispose(); KNormW?.Dispose();
            PostNorm1W?.Dispose(); PostNorm2W?.Dispose();
            PerLayerInpGate?.Dispose(); PerLayerProj?.Dispose();
            PerLayerPostNorm?.Dispose(); OutScale?.Dispose();
            AttnResScore?.Dispose(); FfnResScore?.Dispose();
            AttnQScale?.Dispose();
            WScIn?.Dispose(); WScOut?.Dispose(); WScConv?.Dispose();
            Wqkv?.Dispose(); WGate?.Dispose(); WAlpha?.Dispose(); WBeta?.Dispose(); WOut?.Dispose();
        AttnGate?.Dispose();
            WConv?.Dispose(); SsmA?.Dispose(); SsmDt?.Dispose(); SsmNorm?.Dispose();
            MhcAttnW?.Dispose(); MhcAttnB?.Dispose(); MhcFfnW?.Dispose(); MhcFfnB?.Dispose();
            WRouter?.Dispose(); WRouterBias?.Dispose();
            DisposeDict(WgateExp); DisposeDict(WgateExpBias);
            DisposeDict(WupExp); DisposeDict(WupExpBias);
            DisposeDict(WdownExp); DisposeDict(WdownExpBias);
            WSharedGate?.Dispose(); WSharedGateBias?.Dispose();
            WSharedUp?.Dispose(); WSharedUpBias?.Dispose();
            WSharedDown?.Dispose(); WSharedDownBias?.Dispose();
            SharedGateInp?.Dispose();
            // Null the raw quantized byte[] references too — same rationale as
            // TransformerWeights.Dispose: these can be a model's entire weight
            // footprint in LOH data, and leaving the references rooted in the
            // (now-unreachable) blocks delays reclamation until a compaction.
            RawWq = null; RawWk = null; RawWv = null; RawWo = null;
            RawWgate = null; RawWup = null; RawWf1 = null; RawWf2 = null;
            RawWLatentDown = null; RawWLatentUp = null;
            RawWScIn = null; RawWScOut = null;
            RawWqkvFull = null; RawWGate = null; RawWAlpha = null; RawWBeta = null; RawWOut = null;
            RawRouter = null;
            RawWgateExp = null; RawWupExp = null; RawWdownExp = null;
            RawWSharedGate = null; RawWSharedUp = null; RawWSharedDown = null; RawWSharedGateInp = null;
            _ownedPooled = null;
        }

        private static void DisposeDict(Dictionary<int, Tensor<float>>? dict)
        {
            if (dict is null) return;
            foreach (var t in dict.Values) t.Dispose();
        }

        /// <summary>
        /// Releases the large per-layer payloads for streaming (the 2D float
        /// weights and the raw quantized bytes), keeping the small tensors the
        /// built layers hold by reference (norms and biases) and
        /// <see cref="TensorMeta"/> for reloading. <see cref="Dispose"/> frees
        /// everything on final teardown.
        /// </summary>
        public void ReleaseLayerData()
        {
            // Free only the large payloads: the 2D float weights and the raw
            // quantized bytes. Those are what streaming exists to unload.
            Wq?.Dispose(); Wq = null;
            Wk?.Dispose(); Wk = null;
            Wv?.Dispose(); Wv = null;
            Wo?.Dispose(); Wo = null;
            Wf1?.Dispose(); Wf1 = null;
            Wf2?.Dispose(); Wf2 = null;
            WLatentDown?.Dispose(); WLatentDown = null;
            WLatentUp?.Dispose(); WLatentUp = null;
            WScIn?.Dispose(); WScIn = null;
            WScOut?.Dispose(); WScOut = null;
            Wqkv?.Dispose(); Wqkv = null;
            WGate?.Dispose(); WGate = null;
            WAlpha?.Dispose(); WAlpha = null;
            WBeta?.Dispose(); WBeta = null;
            WOut?.Dispose(); WOut = null;
            WRouter?.Dispose(); WRouter = null;
            DisposeDict(WgateExp); WgateExp = null;
            DisposeDict(WupExp); WupExp = null;
            DisposeDict(WdownExp); WdownExp = null;

            RawWq = null; RawWk = null; RawWv = null; RawWo = null;
            RawWgate = null; RawWup = null; RawWf1 = null; RawWf2 = null;
            RawWLatentDown = null; RawWLatentUp = null;
            RawWScIn = null; RawWScOut = null;
            RawWqkvFull = null; RawWGate = null; RawWAlpha = null; RawWBeta = null; RawWOut = null;
            QuantDtypeWq = null; QuantDtypeWk = null; QuantDtypeWv = null; QuantDtypeWo = null;
            QuantDtypeWgate = null; QuantDtypeWup = null; QuantDtypeWf1 = null; QuantDtypeWf2 = null;
            QuantDtypeWLatentDown = null; QuantDtypeWLatentUp = null;
            QuantDtypeWScIn = null; QuantDtypeWScOut = null;
            QuantDtypeWqkv = null; QuantDtypeWGate = null; QuantDtypeWAlpha = null; QuantDtypeWBeta = null; QuantDtypeWOut = null;
            RawWgateExp = null; RawWupExp = null; RawWdownExp = null;
            QuantDtypeWgateExp = null; QuantDtypeWupExp = null; QuantDtypeWdownExp = null;
            RawRouter = null; QuantDtypeRouter = null;
            WSharedGate?.Dispose(); WSharedGate = null;
            WSharedUp?.Dispose(); WSharedUp = null;
            WSharedDown?.Dispose(); WSharedDown = null;
            RawWSharedGate = null; RawWSharedUp = null; RawWSharedDown = null; RawWSharedGateInp = null;
            QuantDtypeSharedGate = null; QuantDtypeSharedUp = null; QuantDtypeSharedDown = null;

            // Deliberately NOT disposed/nulled: the small tensors the built layers
            // capture by reference for their whole lifetime. NormLayer stores the
            // norm tensor it was handed at construction and TransformerBlock never
            // repoints it (it only copies data into it), and LinearLayer stores the
            // bias tensor directly, so disposing these here left a disposed
            // NativeBuffer in the forward path and the next forward threw
            // ObjectDisposedException on the norm's first read. They are also tiny:
            // Norm1W/Norm1B/Norm2W/Norm2B, QNormW/KNormW, PostNorm1W/PostNorm2W,
            // WqBias/WkBias/WvBias/WoBias, Wf1Bias/Wf2Bias, WRouterBias, the
            // per-expert biases and the F32 short-conv kernel (WScConv).
            // Dispose() still frees them all on final teardown.
        }
    }
}

/// <summary>Loads all weights into memory at once.</summary>
public sealed class TransformerWeightsFull(
    ModelConfig config,
    Tensor<float> embedding,
    Tensor<float>? lmHead,
    Tensor<float> finalNormW,
    Tensor<float>? finalNormB,
TransformerWeights.BlockWeights[] blocks,
    IModelLoader loader,
    Tensor<float>? positionEmbedding = null,
    Tensor<float>? tokenTypeEmbedding = null) : TransformerWeights(config, embedding, lmHead, finalNormW, finalNormB, blocks, loader, positionEmbedding, tokenTypeEmbedding)
{
    public override void InitializeWeights(IProgress<float>? progress = null, CancellationToken? cancellationToken = null)
        => Loader!.LoadAllWeights(this, progress, cancellationToken);
}

/// <summary>
/// Streaming weights — loads and unloads layers as the forward pass advances, keeping a
/// small window resident. <paramref name="positionEmbedding"/>-scale memory stays bounded:
/// as the block loop reaches layer i it unloads the layer <see cref="ResidentWindow"/>
/// behind and asynchronously preloads the layer that far ahead, overlapping I/O with compute.
/// Each agent in LoadMode.Streaming requires its own instance.
/// </summary>
public sealed class TransformerWeightsStreaming : TransformerWeights
{
    public TransformerWeightsStreaming(
        ModelConfig config,
        Tensor<float> embedding,
        Tensor<float>? lmHead,
        Tensor<float> finalNormW,
        Tensor<float>? finalNormB,
        TransformerWeights.BlockWeights[] blocks,
        IModelLoader loader,
        Tensor<float>? positionEmbedding = null,
        Tensor<float>? tokenTypeEmbedding = null)
        : base(config, embedding, lmHead, finalNormW, finalNormB, blocks, loader, positionEmbedding, tokenTypeEmbedding)
    {
        // Layer-derived buffers (fused gate+up, MoE expert planes) acquire through the same
        // pooling, sized by the block allocator, so unloads round-trip everything.
        foreach (BlockWeights b in blocks)
            b.BufferAllocator = AllocateRawBuffer;
    }

    /// <summary>
    /// Desired number of routed experts to keep pinned resident per MoE layer. 0 (the
    /// default) disables MoE residency entirely — every expert of a resident layer is loaded
    /// wholesale, exactly as before. A value &gt; 0 keeps that many most-used experts'
    /// quantized planes pinned across layer unloads and streams the remaining experts on
    /// demand per token; the count is clamped down by <see cref="MoEResidencyPlanner"/> to what
    /// the measured expert working set and the caller's memory budget can hold (evicting if
    /// memory is tight). The effective value wired for a model is exposed through
    /// <see cref="EffectiveResidentExperts"/>. Requires a loader with expert slicing and a MoE
    /// model; otherwise it is ignored.
    /// </summary>
    public int DesiredResidentExperts { get; init; }

    /// <summary>
    /// (E2) Per-layer expert heat used to pre-warm the pin set: the hottest experts of each
    /// layer start resident instead of being discovered token by token. Typically captured
    /// from a previous run's <see cref="GetExpertRouteCounts"/> (see
    /// <see cref="ExpertHeatProfile.FromRouteCounts"/>) or read from an .SMM's
    /// <c>smm.expert_heat</c> metadata. The heat also seeds the touch counts, so the pin set
    /// keeps tracking the profile until live routing overtakes it. Ignored unless
    /// <see cref="DesiredResidentExperts"/> is &gt; 0.
    /// </summary>
    public ExpertHeatProfile? ExpertHeat { get; init; }

    /// <summary>
    /// (E2) Explicit pin list: <c>InitialPins[layer]</c> names the experts to keep pinned for
    /// that block (capped to <see cref="EffectiveResidentExperts"/>), taking precedence over
    /// the profile's choice for that layer. Ignored unless
    /// <see cref="DesiredResidentExperts"/> is &gt; 0.
    /// </summary>
    public IReadOnlyList<int[]>? InitialPins { get; init; }

    /// <summary>Number of routed experts per MoE layer actually kept resident after the
    /// planner clamped <see cref="DesiredResidentExperts"/> to the memory budget (0 when
    /// residency is disabled, e.g. dense models or loaders without expert slicing).</summary>
    public int EffectiveResidentExperts { get; private set; }

    /// <summary>Retained bytes currently held for pinned MoE experts across layer unloads.
    /// For diagnostics.</summary>
    public long PinnedExpertBytes { get; private set; }

    /// <summary>
    /// (E1) Snapshot of per-layer, per-expert route counts accumulated since load — the
    /// working-set signal behind pinning, exposed for offline analysis (row = block index,
    /// column = expert id). Empty when residency is off, and a fresh copy each call so the
    /// caller cannot alias the live counters. Call <see cref="ResetExpertResidencyStats"/>
    /// between runs to isolate one run's routing.
    /// </summary>
    public int[][] GetExpertRouteCounts()
    {
        if (_moeLayers is null) return [];
        var snapshot = new int[_moeLayers.Length][];
        for (int i = 0; i < _moeLayers.Length; i++)
            snapshot[i] = (int[])_moeLayers[i].Touches.Clone();
        return snapshot;
    }

    /// <summary>
    /// (E3) Total routed-expert selections that had to be read on demand because the expert
    /// was not resident, accumulated since load or the last
    /// <see cref="ResetExpertResidencyStats"/>. This is the real storage cost of the working
    /// set; a single-token decode forward contributes its per-layer misses here.
    /// </summary>
    public long ExpertMisses => _expertMissesTotal;

    /// <summary>(E3) On-demand expert loads per MoE layer (index = block); a fresh copy.</summary>
    public long[] GetExpertMissesPerLayer() => (long[])_expertMissesPerLayer.Clone();

    /// <summary>Pinned expert ids per layer (the set protected across the next unload); a
    /// fresh copy, empty when residency is off.</summary>
    public int[][] GetPinnedExperts()
    {
        if (_moeLayers is null) return [];
        var snapshot = new int[_moeLayers.Length][];
        for (int i = 0; i < _moeLayers.Length; i++)
            snapshot[i] = [.. _moeLayers[i].Pinned];
        return snapshot;
    }

    /// <summary>Expert ids currently loaded into each layer's weight dicts; a fresh copy,
    /// empty when residency is off.</summary>
    public int[][] GetResidentExperts()
    {
        if (_moeLayers is null) return [];
        var snapshot = new int[_moeLayers.Length][];
        for (int i = 0; i < _moeLayers.Length; i++)
            snapshot[i] = [.. _moeLayers[i].Resident];
        return snapshot;
    }

    /// <summary>
    /// Clears the route counts and miss counters so the next run can be measured in isolation.
    /// The resident and pinned byte sets are left untouched, but the pin <em>selection</em> is
    /// recomputed from touch counts on the next routing step, so a reset before a pass means
    /// that pass alone decides what stays pinned.
    /// </summary>
    public void ResetExpertResidencyStats()
    {
        _expertMissesTotal = 0;
        if (_expertMissesPerLayer.Length > 0) Array.Clear(_expertMissesPerLayer);
        if (_moeLayers is null) return;
        foreach (var layer in _moeLayers)
            Array.Clear(layer.Touches);
    }
    /// <summary>
    /// Layers kept resident on either side of the block loop's current position. 0 would
    /// unload the current layer before its successors finish and is not valid; the default is
    /// the historical stride of one (unload one behind, preload one ahead), so ≈3 layers are
    /// resident at any moment. Larger values keep more layers hot between tokens in exchange
    /// for memory. The pool retention budget follows it: enough to cover the layers in flight
    /// plus the layer the loop is loading next, so the hot reload cycle never reallocates.
    /// </summary>
    private int _residentWindow = 1;
    public int ResidentWindow
    {
        get => _residentWindow;
        set
        {
            _residentWindow = Math.Max(1, value);
            UpdatePoolBudget();
        }
    }

    internal void UpdatePoolBudget()
    {
        if (_peakLayerBytes > 0)
            _rawBuffers.MaxRetainedBytes = (long)(_residentWindow + 2) * _peakLayerBytes;
    }

    /// <summary>Largest single-layer raw+derived footprint seen; the pool budget is
    /// <c>(ResidentWindow + 2) × this</c> so a free and its next acquire never cross an
    /// eviction in steady state.</summary>
    private long _peakLayerBytes;

    /// <summary>Reference to the TransformerBlock[] so loaded weights can be pushed via SetWeights.</summary>
    internal Layers.TransformerBlock[]? BlockRefs { get; set; }

    private readonly Core.Memory.ByteBufferPool _rawBuffers = new();

    /// <summary>
    /// Borrows a raw quantized buffer for a block tensor from the reuse pool (bounded by
    /// <see cref="ResidentWindow"/>). The pool grows its budget with the largest tensor seen
    /// times the resident window, so a sliding decode keeps allocations at zero in steady state.
    /// </summary>
    public override byte[] AllocateRawBuffer(int byteCount)
    {
        _rawBuffers.ResidentLayers = ResidentWindow;
        return _rawBuffers.Acquire(byteCount);
    }

    /// <summary>Returns a layer's previously acquired raw buffers to the reuse pool.</summary>
    private void ReleaseRawBuffers(IEnumerable<byte[]> buffers)
    {
        foreach (var buffer in buffers)
            _rawBuffers.Release(buffer);
    }

    /// <summary>Retained bytes currently held by the streaming buffer pool. For diagnostics.</summary>
    public long PoolRetainedBytes => _rawBuffers.RetainedBytes;

    /// <summary>Pool borrows that reused an existing buffer. For diagnostics.</summary>
    public long PoolHits => _rawBuffers.Hits;

    /// <summary>Pool borrows that allocated a fresh array. For diagnostics.</summary>
    public long PoolMisses => _rawBuffers.Misses;

    // ── MoE expert residency ────────────────────────────────────────────────────────────────
    // When enabled, each MoE layer routes against a resident subset (the most-touched experts
    // since the layer last loaded) whose quantized planes survive FreeLayer; experts selected
    // but not resident are loaded on demand for that token and released with the layer. Pinned
    // bytes live in the per-layer store instead of the buffer pool, so they round-trip across
    // unloads without competing with the layer rotation.
    private MoEResidencyLayer[]? _moeLayers;

    /// <summary>Cumulative on-demand expert loads per layer (index = block); E3 read-out.</summary>
    private long[] _expertMissesPerLayer = [];
    /// <summary>Cumulative on-demand expert loads across all layers.</summary>
    private long _expertMissesTotal;

    private sealed class MoEResidencyLayer
    {
        /// <summary>Per-expert route counts; the most-touched become the pinned set.</summary>
        public int[] Touches = [];

        /// <summary>Experts seeded from an explicit pin list / heat profile to pin first.</summary>
        public readonly HashSet<int> SeedPins = [];

        /// <summary>Experts whose bytes are currently in the block's weight dicts.</summary>
        public readonly HashSet<int> Resident = [];

        /// <summary>Experts protected across FreeLayer (top <c>EffectiveResidentExperts</c> by touch).</summary>
        public readonly HashSet<int> Pinned = [];

        /// <summary>Long-lived store holding the pinned experts' planes across layer unloads.</summary>
        public readonly Dictionary<int, (byte[] gate, byte[] up, byte[] down)> PinStore = [];
    }

    private sealed class MoEResidencyHost(TransformerWeightsStreaming owner, int layerIndex, MoEResidencyLayer state)
        : Layers.Ffn.IExpertResidencyHost
    {
        public void EnsureExpertsLoaded(ReadOnlySpan<int> expertIndices)
            => owner.LoadResidentExperts(layerIndex, state, expertIndices);
    }

    /// <summary>
    /// Wires the residency engine into the given transformer blocks (called by
    /// <see cref="ModelFactory"/> after weights initialisation and block construction). Returns
    /// the effective per-layer expert count wired; 0 means residency stays off. The budget is
    /// normally derived from <see cref="GC.GetGCMemoryInfo"/> but can be overridden for tests.
    /// </summary>
    internal int AttachExpertResidency(Layers.TransformerBlock[] blocks, long? usableBudgetBytes = null)
    {
        EffectiveResidentExperts = 0;
        _moeLayers = null;
        _expertMissesPerLayer = [];
        _expertMissesTotal = 0;
        if (DesiredResidentExperts <= 0) return 0;
        if (Loader is null || !Loader.SupportsExpertSlicing) return 0;
        if (Config.NumExperts <= 0 || blocks.Length != Blocks.Length) return 0;

        bool anyMoE = false;
        for (int i = 0; i < blocks.Length; i++)
            if (blocks[i].Ffn is Layers.Ffn.MoEFfnLayer) { anyMoE = true; break; }
        if (!anyMoE) return 0;

        long perExpertBytes = MeasureExpertBytes();
        if (perExpertBytes <= 0) return 0;

        long budget = usableBudgetBytes ?? UsableMemoryBudget();
        int budgetAllows = MoEResidencyPlanner.SuggestResidentExperts(budget, perExpertBytes, Config.NumLayers, Config.NumExperts);
        int effective = Math.Min(DesiredResidentExperts, budgetAllows);

        _moeLayers = new MoEResidencyLayer[blocks.Length];
        _expertMissesPerLayer = new long[blocks.Length];
        for (int i = 0; i < _moeLayers.Length; i++)
            _moeLayers[i] = new MoEResidencyLayer { Touches = new int[Config.NumExperts] };

        for (int i = 0; i < blocks.Length; i++)
            if (blocks[i].Ffn is Layers.Ffn.MoEFfnLayer moe)
                moe.ExpertResidency = new MoEResidencyHost(this, i, _moeLayers[i]);

        EffectiveResidentExperts = effective;
        SeedExpertResidency();
        return effective;
    }

    /// <summary>
    /// (E2) Seeds each layer's touch counts from <see cref="ExpertHeat"/> and its
    /// <see cref="MoEResidencyLayer.SeedPins"/> from <see cref="InitialPins"/> (else the
    /// profile's hottest experts), so the pin set starts populated instead of empty.
    /// </summary>
    private void SeedExpertResidency()
    {
        if (_moeLayers is null) return;
        int effective = EffectiveResidentExperts;

        for (int i = 0; i < _moeLayers.Length; i++)
        {
            var state = _moeLayers[i];

            if (ExpertHeat is { } heat && heat.NumExperts > 0)
            {
                int n = Math.Min(state.Touches.Length, heat.NumExperts);
                for (int e = 0; e < n; e++)
                {
                    long h = heat.HeatFor(i, e);
                    if (h > 0) state.Touches[e] += (int)Math.Min(h, int.MaxValue);
                }
            }

            int[] seed;
            if (InitialPins is not null && i < InitialPins.Count && InitialPins[i] is not null)
                seed = [.. InitialPins[i].Where(e => e >= 0 && e < state.Touches.Length).Take(effective)];
            else if (ExpertHeat is { } hp)
                seed = hp.TopExperts(i, effective);
            else
                seed = [];

            foreach (int e in seed) state.SeedPins.Add(e);
        }
    }

    /// <summary>Bytes one routed expert costs across the three projections of a single MoE
    /// layer (all layers share the geometry), read from the metadata populated at init.</summary>
    private long MeasureExpertBytes()
    {
        var meta = Blocks[0].TensorMeta;
        long sum = 0;
        if (meta.TryGetValue("RawWgateExp_0", out var g)) sum += g.Size;
        if (meta.TryGetValue("RawWupExp_0", out var u)) sum += u.Size;
        if (meta.TryGetValue("RawWdownExp_0", out var d)) sum += d.Size;
        return sum;
    }

    /// <summary>Managed-heap budget for expert residency: total available memory minus a
    /// reserve so pinned experts plus the layer window, activations and KV cache never
    /// overflow it. The planner applies further headroom on top.</summary>
    private static long UsableMemoryBudget()
    {
        long total = GC.GetGCMemoryInfo().TotalAvailableMemoryBytes;
        if (total <= 0) total = 4L << 30;
        long reserve = Math.Max(512L << 20, total / 4);
        return Math.Max(0, total - reserve);
    }

    /// <summary>Copies the pinned experts' planes back into the layer's weight dicts after a
    /// fresh load so the follow-up <c>SetWeights</c> pushes them and the forward finds them.</summary>
    private void RehydratePins(int layerIndex, MoEResidencyLayer state)
    {
        if (state.PinStore.Count == 0) return;
        var block = Blocks[layerIndex];
        foreach (var (e, bytes) in state.PinStore)
        {
            block.RawWgateExp ??= [];
            block.RawWupExp ??= [];
            block.RawWdownExp ??= [];
            block.RawWgateExp[e] = bytes.gate;
            block.RawWupExp[e] = bytes.up;
            block.RawWdownExp[e] = bytes.down;
            state.Resident.Add(e);
        }
    }

    /// <summary>Called by the MoE forward with the union of experts its router selected for
    /// the batch. Loads any non-resident selection on demand, records touches, and refreshes
    /// the pinned set for the next unload.</summary>
    private void LoadResidentExperts(int layerIndex, MoEResidencyLayer state, ReadOnlySpan<int> expertIndices)
    {
        var block = Blocks[layerIndex];
        var ffn = BlockRefs?[layerIndex]?.Ffn;
        if (ffn is null) return;

        var toLoad = new List<int>();
        foreach (int e in expertIndices)
        {
            if (e < 0 || e >= Config.NumExperts) continue;
            state.Touches[e]++;
            if (state.Resident.Contains(e)) continue;
            toLoad.Add(e);
        }

        // (E2) Pre-warm: pull the seeded pinned experts in on the layer's first touch even if
        // the router did not pick them this batch, so a tuned profile is resident from the
        // start rather than discovered token by token.
        foreach (int e in state.SeedPins)
        {
            if (e < 0 || e >= Config.NumExperts) continue;
            if (state.Resident.Contains(e) || toLoad.Contains(e)) continue;
            toLoad.Add(e);
        }

        if (toLoad.Count > 0)
        {
            // E3: an expert selected but not resident is a miss served from storage.
            _expertMissesPerLayer[layerIndex] += toLoad.Count;
            _expertMissesTotal += toLoad.Count;
        }

        if (toLoad.Count > 0 && Loader is not null)
        {
            Loader.LoadExpertWeights(layerIndex, toLoad, this);
            foreach (int e in toLoad)
            {
                ffn.SetExpertRawWeight(e,
                    block.RawWgateExp is not null && block.RawWgateExp.TryGetValue(e, out var g) ? g : null,
                    block.RawWupExp is not null && block.RawWupExp.TryGetValue(e, out var u) ? u : null,
                    block.RawWdownExp is not null && block.RawWdownExp.TryGetValue(e, out var d) ? d : null,
                    block.WgateExpBias is not null && block.WgateExpBias.TryGetValue(e, out var gb) ? gb : null,
                    block.WupExpBias is not null && block.WupExpBias.TryGetValue(e, out var ub) ? ub : null,
                    block.WdownExpBias is not null && block.WdownExpBias.TryGetValue(e, out var db) ? db : null);
                state.Resident.Add(e);
            }
        }

        UpdatePins(state);
    }

    /// <summary>Recomputes the pinned set as the <see cref="EffectiveResidentExperts"/> most
    /// touched experts (ties broken by index for determinism).</summary>
    private void UpdatePins(MoEResidencyLayer state)
    {
        state.Pinned.Clear();
        int desired = Math.Min(EffectiveResidentExperts, state.Touches.Length);
        if (desired <= 0) return;

        // (E2) The seeded experts (explicit pin list / heat profile) are honored first; the
        // remaining slots go to the most-touched experts (ties by index). With no seed this is
        // exactly the historical top-N selection.
        foreach (int e in state.SeedPins)
        {
            if (state.Pinned.Count >= desired) break;
            if (e >= 0 && e < state.Touches.Length) state.Pinned.Add(e);
        }
        if (state.Pinned.Count >= desired) return;

        Span<(int id, int count)> order = stackalloc (int, int)[state.Touches.Length];
        for (int i = 0; i < state.Touches.Length; i++) order[i] = (i, state.Touches[i]);
        order.Sort((a, b) => b.count != a.count ? b.count.CompareTo(a.count) : a.id.CompareTo(b.id));
        for (int i = 0; i < order.Length && state.Pinned.Count < desired; i++)
            state.Pinned.Add(order[i].id);
    }

    /// <summary>Moves the current pinned experts' planes out of the block into the long-lived
    /// store before <see cref="FreeLayer"/> captures the rest, so they never return to the pool.
    /// Entries that fell out of the pinned set are released with the layer. Returns the byte
    /// count retained across this unload.</summary>
    private long DetachPins(int layerIndex, MoEResidencyLayer state)
    {
        var block = Blocks[layerIndex];
        foreach (int e in state.Resident.ToArray())
        {
            if (!state.Pinned.Contains(e)) continue;
            byte[]? gate = block.RawWgateExp is not null && block.RawWgateExp.Remove(e, out var g) ? g : null;
            byte[]? up = block.RawWupExp is not null && block.RawWupExp.Remove(e, out var u) ? u : null;
            byte[]? down = block.RawWdownExp is not null && block.RawWdownExp.Remove(e, out var d) ? d : null;
            if (gate is null || up is null || down is null) continue;
            state.PinStore[e] = (gate, up, down);
            state.Resident.Remove(e);
        }

        foreach (int e in state.PinStore.Keys.ToArray())
            if (!state.Pinned.Contains(e))
                state.PinStore.Remove(e);

        long retained = 0;
        foreach (var bytes in state.PinStore.Values) retained += bytes.gate.Length + bytes.up.Length + bytes.down.Length;
        return retained;
    }

    // Async preload tracking
    private Task? _preloadTask;
    private int _preloadLayerIndex = -1;
    private readonly Lock _preloadLock = new();

    /// <summary>Tracks which layers have been pushed into their TransformerBlock's LinearLayers.</summary>
    private readonly HashSet<int> _pushedLayers = [];

    /// <summary>
    /// Metadata-only initialisation — reads the GGUF header and populates
    /// <see cref="TransformerWeights.GgufMeta"/> and per-block
    /// <see cref="BlockWeights.TensorMeta"/> without loading any weight data.
    /// </summary>
    public override void InitializeWeights(IProgress<float>? progress = null, CancellationToken? cancellationToken = null)
    {
        var meta = Format.ModelFormatHelpers.LoadMetaForFile(GgufPath!);
        GgufMeta = meta;
        IsMoE = IsMoEGguf(meta.Tensors);

        // Populate TensorMeta for all blocks (file offsets, sizes, dtypes)
        foreach (var info in meta.Tensors)
        {
            var (target, block, rawField) = ResolveTarget(info.Name);

            // Gemma-style post-attention / post-FFN norms are 1D and carry no raw field,
            // so they are invisible to the raw-field scan below. BuildBlock creates their
            // NormLayers only when the tensor already exists, and a streaming load builds
            // the blocks before any layer data is read: without these the two norms are
            // silently dropped and Gemma-3 generates garbage. Pre-allocate the tensors so
            // BuildBlock wires the layers; the per-layer reload fills them in place (they
            // are kept resident across frees — see ReleaseLayerData).
            if (block != null)
            {
                // Qwen3.5 reuses post_attention_norm as the pre-FFN norm; it must
                // land in Norm2W, not Gemma-3's post-attention Norm1.
                if (info.Name.Contains("post_attention_norm", StringComparison.OrdinalIgnoreCase)
                    && !Config.IsQwen35)
                    block.PostNorm1W ??= new Tensor<float>(Config.HiddenDim);
                else if (info.Name.Contains("post_ffw_norm", StringComparison.OrdinalIgnoreCase))
                    block.PostNorm2W ??= new Tensor<float>(Config.HiddenDim);
            }

            if (block != null && rawField != null)
                {
                    if (rawField == "RawWqkv")
                    {
                        // Fused QKV: register individual TensorMeta entries so the
                        // AttentionLayer constructor reads the correct dtype instead
                        // of defaulting to F32.
                        long qkvSize = Core.Quantization.QuantizationOps.GetRawTensorByteCount(info.Shape, info.Dtype);
                        int partSize = (int)(qkvSize / 3);
                        long baseOffset = meta.DataOffset + info.Offset;
                        SetTensorMeta(block, "RawWq", baseOffset, partSize, info.Dtype);
                        SetTensorMeta(block, "RawWk", baseOffset + partSize, partSize, info.Dtype);
                        SetTensorMeta(block, "RawWv", baseOffset + partSize * 2, partSize, info.Dtype);
                    }
                    else if (Format.FusedExpertLayout.IsFusedField(rawField) && info.Shape.Length == 3)
                    {
                        // Fused MoE expert stack: the loader slices this 3D tensor into
                        // per-expert planes when the layer's bytes are read, but the
                        // FfnLayer is constructed from TensorMeta BEFORE that happens.
                        // Without these entries DtypeFromMeta("RawWgateExp_e") misses and
                        // every expert falls back to F32, so the quantized bytes are then
                        // rejected as the wrong size at load time. The plane geometry is
                        // shared with GgufLoader's slicer; see FusedExpertLayout.
                        var layout = Format.FusedExpertLayout.Create(rawField, info.Shape, info.Dtype);
                        long baseOffset = meta.DataOffset + info.Offset;
                        for (int e = 0; e < layout.NumExperts; e++)
                            SetTensorMeta(block, $"{layout.FieldPrefix}{e}", baseOffset + layout.OffsetOf(e), layout.PlaneSizeBytes, info.Dtype);
                    }
                    else
                    {
                        long rawSize = Core.Quantization.QuantizationOps.GetRawTensorByteCount(info.Shape, info.Dtype);
                        if (rawSize > 0)
                            SetTensorMeta(block, rawField, meta.DataOffset + info.Offset, (int)rawSize, info.Dtype);
                    }
                }
        }

        _pushedLayers.Clear();
        progress?.Report(1f);

        // Load global non-block tensors (embedding, final norm, lm_head).
        // These are not per-layer and must be present before any forward pass.
        Loader!.LoadGlobalTensors(this, cancellationToken);

        // Layer 0 async preload is deferred to CreateTransformer after
        // BlockRefs is set, to avoid racing with BuildBlock reading Blocks[0].
    }

    /// <summary>
    /// Ensures the given layer is loaded and pushed into its TransformerBlock.
    /// If an async preload is running for this layer, waits for it to complete first.
    /// Otherwise loads synchronously.
    /// </summary>
    public void EnsureLayerLoadedSync(int layerIndex)
    {
        if (layerIndex < 0 || layerIndex >= Blocks.Length) return;

        // Wait for an in-flight preload of THIS layer before inspecting its state.
        // LoadLayerWeights fills the block one tensor at a time, so checking Wq/RawWq
        // first can observe a half-filled block (attention bytes present, FFN still
        // missing) and skip the wait — pushing a partially loaded layer into the
        // TransformerBlock. Waiting on the task guarantees the whole block finished.
        lock (_preloadLock)
        {
            if (_preloadTask != null && _preloadLayerIndex == layerIndex)
            {
                _preloadTask.GetAwaiter().GetResult();
                _preloadTask = null;
                _preloadLayerIndex = -1;
            }
        }

        bool needsPush = false;

        // For fused QKV models (e.g. Phi-3), Wq is never set — only RawWq is.
        // Short-conv-only layers have neither: their payload is WScIn/WScOut.
        if (!Blocks[layerIndex].HasAttachedWeights())
        {
            // With MoE residency active the load must not re-read every routed expert: the
            // pinned ones come back from the per-layer store below, the rest load on demand.
            if (_moeLayers is not null)
                Loader!.LoadLayerNonExpertWeights(layerIndex, this);
            else
                Loader!.LoadLayerWeights(layerIndex, this);
            needsPush = true;
        }

        if (needsPush || !_pushedLayers.Contains(layerIndex))
        {
            // Restore the pinned experts' planes into the dicts before SetWeights pushes them,
            // so a freshly loaded MoE layer starts with exactly its resident set wired.
            if (_moeLayers is not null)
                RehydratePins(layerIndex, _moeLayers[layerIndex]);
            BlockRefs?[layerIndex]?.SetWeights(Blocks[layerIndex]);
            _pushedLayers.Add(layerIndex);
        }

        // Learn the peak per-layer footprint so the pool budget covers the layers in the
        // resident window (free N−1 → acquire N+1 never crosses an eviction in steady state).
        long layerBytes = Blocks[layerIndex].AttachedRawBytes();
        if (layerBytes > _peakLayerBytes)
        {
            _peakLayerBytes = layerBytes;
            UpdatePoolBudget();
        }
    }

    /// <summary>
    /// Fires a background task to load the given layer's raw+float data.
    /// Does NOT push into the TransformerBlock — that happens on the forward
    /// thread when <see cref="EnsureLayerLoadedSync"/> is called for this layer.
    /// </summary>
    public void PreloadLayerAsync(int layerIndex)
    {
        if (layerIndex < 0 || layerIndex >= Blocks.Length) return;
        if (Blocks[layerIndex].HasAttachedWeights()) return;

        lock (_preloadLock)
        {
            _preloadTask = Task.Run(() =>
            {
                // With MoE residency active the preload skips the routed experts exactly like
                // the synchronous load; the pinned set is restored at push time.
                if (_moeLayers is not null)
                    Loader!.LoadLayerNonExpertWeights(layerIndex, this);
                else
                    Loader!.LoadLayerWeights(layerIndex, this);
            });
            _preloadLayerIndex = layerIndex;
        }
    }

    /// <summary>
    /// Frees all weight data (float tensors + raw quantized data) for a layer.
    /// The layer's <see cref="BlockWeights.TensorMeta"/> is preserved so it
    /// can be reloaded later.
    /// </summary>
    public void FreeLayer(int layerIndex)
    {
        if (layerIndex < 0 || layerIndex >= Blocks.Length) return;
        if (!Blocks[layerIndex].HasAttachedWeights()) return;

        // With MoE residency active, move the pinned experts' planes out of the block before
        // capture so they are NOT returned to the pool but stay in the per-layer store across
        // this unload. Everything else (including experts that fell out of the pinned set and
        // one-token on-demand loads) is captured and recycled as before.
        if (_moeLayers is not null)
            PinnedExpertBytes = DetachPins(layerIndex, _moeLayers[layerIndex]);

        // Snapshot the raw quantized buffers before they are cleared so they can be
        // recycled for the next layer that takes this one's place in the resident window.
        // Include layer-derived buffers (fused gate+up) registered on the block.
        var owned = Blocks[layerIndex].CaptureOwnedBuffers();
        var rawBuffers = Blocks[layerIndex].CaptureRawBuffers().ToArray();

        // Push empty weights into LinearLayers (clears raw data references)
        BlockRefs?[layerIndex]?.SetWeights(new BlockWeights());

        // Free float tensors in LinearLayers (disposes pre-allocated tensors)
        BlockRefs?[layerIndex]?.FreeFloatWeights();

        // Dispose float tensors and null all fields in BlockWeights; keeps TensorMeta
        Blocks[layerIndex].ReleaseLayerData();

        // With residency active, Reset the per-layer resident bookkeeping: dicts are empty now
        // (pinned planes live in PinStore and reappear on the next load), so no expert counts
        // as present until RehydratePins or an on-demand load adds it back.
        if (_moeLayers is not null)
        {
            var state = _moeLayers[layerIndex];
            state.Resident.Clear();
        }

        // Return the layer's raw buffers to the reuse pool (no-op reverse: a fresh load
        // acquires them again, so the hot rotation allocates nothing).
        ReleaseRawBuffers(rawBuffers);
        if (owned is { Count: > 0 }) ReleaseRawBuffers(owned);

        _pushedLayers.Remove(layerIndex);
    }

    /// <summary>
    /// Called after a forward pass once the block loop has finished. The loop has already
    /// kept a bounded resident window (layers near the end of the pass plus the preload for
    /// the next), so all layers must NOT be freed here: freeing everything forced every token
    /// to reload the whole model serially (measured at ~430 MiB of managed allocation and 3×
    /// wall time per decode step). Instead, warm the next pass by preloading layer 0, which
    /// the next pass's first block consumes. Layers inside <see cref="ResidentWindow"/> of the
    /// end stay loaded and their blocks skip the reload on the next pass. A small-window loop
    /// churns LOH-weight buffers each token, and with rare gen2 collections that churn would
    /// accumulate as live memory (measured +~30 MiB/token at window 1); pace a full collection
    /// between tokens so the footprint stays bounded — streaming is the low-memory mode and may
    /// trade speed for it, so a blocking collection here is the right trade.
    /// </summary>
    public void PrepareForNextForward()
    {
        MaybeCollectGen2();
        PreloadLayerAsync(0);
    }

    private void MaybeCollectGen2()
    {
        long now = GC.GetTotalAllocatedBytes();
        if (now - _lastGen2Check > Gen2CollectionBudget)
        {
            _lastGen2Check = now;
            GC.Collect(2, GCCollectionMode.Forced, blocking: true, compacting: false);
        }
    }

    /// <summary>Allocate-budget between throttled gen2 collections (≈ one layer's worth of
    /// raw+derived buffers, so a window-1 token boundary triggers at most one).</summary>
    private const long Gen2CollectionBudget = 16L * 1024 * 1024;
    private long _lastGen2Check = -1;
}


