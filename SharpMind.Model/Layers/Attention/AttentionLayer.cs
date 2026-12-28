using System.Runtime.CompilerServices;
using JigSawDotNet;
using SharpMind.Core;
using SharpMind.Core.Embeddings;
using SharpMind.Core.Quantization;
using SharpMind.Core.Tensors;
using SharpMind.Core.Threading;
using SharpMind.Core.Training;
using SharpMind.Model.Config;

namespace SharpMind.Model.Layers.Attention;

    public abstract class AttentionLayer : IDisposable
    {
        private const string NS = $"{nameof(SharpMind)}.{nameof(Model)}.{nameof(Layers)}.{nameof(Attention)}.{nameof(AttentionKernels)}";

        protected readonly ModelConfig Config;

        /// <summary>
        /// Per-head key/value dimension for <em>this</em> layer. Models with a
        /// hybrid attention geometry (gemma4) use a different head dim on
        /// sliding-window layers (256) than on full-attention layers (512), so
        /// the global <see cref="ModelConfig.HeadDim"/> must not be used here.
        /// </summary>
        protected readonly int HeadDim;

        /// <summary>
        /// Index of the owning transformer block. A KV-sharing layer (gemma4)
        /// reads another layer's cache, so <see cref="Forward"/> uses this to
        /// decide whether it may write to the cache it was handed.
        /// </summary>
        protected readonly int LayerIndex;

        public readonly LinearLayer Wq;
        public readonly LinearLayer Wk;
        public readonly LinearLayer Wv;
        public readonly LinearLayer Wo;
        public readonly PositionalEncoder PositionalEncoder;
        private NormLayer? _qNorm;
        private NormLayer? _kNorm;
        private NormLayer? _vNorm;
        private Tensor<float>? _qScale;
        private readonly bool _gatedOutput;
        private readonly LinearLayer? _headGate;
        private FusedQkvWide? _fusedQkv;
        private bool _fusedQkvTried;
        private readonly Lock _fusedLock = new();
        private bool _disposed;

    // Multi-head Latent Attention (DeepSeek V2/V3, Moonlight).
    //
    // MLA has no per-head key or value projection. It keeps the plain Q slot for
    // the query and reuses the K/V slots for its two projections, because
    // nothing else reads them for such a model:
    //   Wk = attn_kv_a_mqa  [hidden  -> kvLoraRank + rope]      (compresses)
    //   Wv = attn_kv_b      [kvLora  -> heads x (nope | v)]    (expands)
    //   _kvANorm            RMSNorm over the latent
    //   _mlaRope            a ropeDim-wide rotary encoder applied to the rope
    //                       slice only (q_rope per head, k_rope once per token)
    // The projections stay float exactly as q/k/v already do, so the float
    // dequant plumbing is shared and the absorbed decode can read kv_b directly.
    private NormLayer? _kvANorm;
    private readonly PositionalEncoder? _mlaRope;
    private readonly int _kvLoraRank;
    private readonly int _mlaNopeDim;
    private readonly int _mlaRopeDim;
    private readonly int _mlaVDim;

        public NormLayer? QNorm => _qNorm;
        public NormLayer? KNorm => _kNorm;
        public NormLayer? VNorm => _vNorm;

    [PuzzleCornerPiece(SharpMindConfig.KeyAttentionQ8,
        SharpMindConfig.ValMhaFlashQ8_0Avx2, NS + "." + nameof(AttentionKernels.ScaledDotProductFlashQ8_0AVX2),
        SharpMindConfig.ValMhaFlashQ8_0Fma, NS + "." + nameof(AttentionKernels.ScaledDotProductFlashQ8_0FMA),
        SharpMindConfig.ValMhaFlashQ8_0Scalar, NS + "." + nameof(AttentionKernels.ScaledDotProductFlashQ8_0Scalar),
        SharpMindConfig.ValGqaFlashQ8_0Avx2, NS + "." + nameof(AttentionKernels.ScaledDotProductFlashQ8_0AVX2),
        SharpMindConfig.ValGqaFlashQ8_0Fma, NS + "." + nameof(AttentionKernels.ScaledDotProductFlashQ8_0FMA),
        SharpMindConfig.ValGqaFlashQ8_0Scalar, NS + "." + nameof(AttentionKernels.ScaledDotProductFlashQ8_0Scalar),
        SharpMindConfig.ValMqaFlashQ8_0Avx2, NS + "." + nameof(AttentionKernels.ScaledDotProductFlashQ8_0AVX2),
        SharpMindConfig.ValMqaFlashQ8_0Fma, NS + "." + nameof(AttentionKernels.ScaledDotProductFlashQ8_0FMA),
        SharpMindConfig.ValMqaFlashQ8_0Scalar, NS + "." + nameof(AttentionKernels.ScaledDotProductFlashQ8_0Scalar))]
    public abstract unsafe void ScaledDotProductQ8_0(float* q, byte* kQuant, byte* vQuant, float* output,
        int seqLen, int kvLen, int headDim, float scale, bool causal,
        int qStride, int oStride, float alibiSlope, int windowSize);

    [PuzzleCornerPiece(SharpMindConfig.KeyAttentionQ4,
        SharpMindConfig.ValMhaFlashQ4_0Avx2, NS + "." + nameof(AttentionKernels.ScaledDotProductFlashQ4_0AVX2),
        SharpMindConfig.ValMhaFlashQ4_0Fma, NS + "." + nameof(AttentionKernels.ScaledDotProductFlashQ4_0FMA),
        SharpMindConfig.ValMhaFlashQ4_0Scalar, NS + "." + nameof(AttentionKernels.ScaledDotProductFlashQ4_0Scalar),
        SharpMindConfig.ValGqaFlashQ4_0Avx2, NS + "." + nameof(AttentionKernels.ScaledDotProductFlashQ4_0AVX2),
        SharpMindConfig.ValGqaFlashQ4_0Fma, NS + "." + nameof(AttentionKernels.ScaledDotProductFlashQ4_0FMA),
        SharpMindConfig.ValGqaFlashQ4_0Scalar, NS + "." + nameof(AttentionKernels.ScaledDotProductFlashQ4_0Scalar),
        SharpMindConfig.ValMqaFlashQ4_0Avx2, NS + "." + nameof(AttentionKernels.ScaledDotProductFlashQ4_0AVX2),
        SharpMindConfig.ValMqaFlashQ4_0Fma, NS + "." + nameof(AttentionKernels.ScaledDotProductFlashQ4_0FMA),
        SharpMindConfig.ValMqaFlashQ4_0Scalar, NS + "." + nameof(AttentionKernels.ScaledDotProductFlashQ4_0Scalar))]
    public abstract unsafe void ScaledDotProductQ4_0(float* q, byte* kQuant, byte* vQuant, float* output,
        int seqLen, int kvLen, int headDim, float scale, bool causal,
        int qStride, int oStride, float alibiSlope, int windowSize);

    [PuzzleCornerPiece(SharpMindConfig.KeyAttentionF16,
        SharpMindConfig.ValMhaFlashF16Avx2, NS + "." + nameof(AttentionKernels.ScaledDotProductFlashF16AVX2),
        SharpMindConfig.ValMhaFlashF16Fma, NS + "." + nameof(AttentionKernels.ScaledDotProductFlashF16FMA),
        SharpMindConfig.ValMhaFlashF16Scalar, NS + "." + nameof(AttentionKernels.ScaledDotProductFlashF16Scalar),
        SharpMindConfig.ValGqaFlashF16Avx2, NS + "." + nameof(AttentionKernels.ScaledDotProductFlashF16AVX2),
        SharpMindConfig.ValGqaFlashF16Fma, NS + "." + nameof(AttentionKernels.ScaledDotProductFlashF16FMA),
        SharpMindConfig.ValGqaFlashF16Scalar, NS + "." + nameof(AttentionKernels.ScaledDotProductFlashF16Scalar),
        SharpMindConfig.ValMqaFlashF16Avx2, NS + "." + nameof(AttentionKernels.ScaledDotProductFlashF16AVX2),
        SharpMindConfig.ValMqaFlashF16Fma, NS + "." + nameof(AttentionKernels.ScaledDotProductFlashF16FMA),
        SharpMindConfig.ValMqaFlashF16Scalar, NS + "." + nameof(AttentionKernels.ScaledDotProductFlashF16Scalar))]
    public abstract unsafe void ScaledDotProductF16(float* q, byte* kQuant, byte* vQuant, float* output,
        int seqLen, int kvLen, int headDim, float scale, bool causal,
        int qStride, int oStride, float alibiSlope, int windowSize);

    [PuzzleCornerPiece(SharpMindConfig.KeyAttentionI8,
        SharpMindConfig.ValMhaFlashI8Avx2, NS + "." + nameof(AttentionKernels.ScaledDotProductFlashI8AVX2),
        SharpMindConfig.ValMhaFlashI8Fma, NS + "." + nameof(AttentionKernels.ScaledDotProductFlashI8FMA),
        SharpMindConfig.ValMhaFlashI8Scalar, NS + "." + nameof(AttentionKernels.ScaledDotProductFlashI8Scalar),
        SharpMindConfig.ValGqaFlashI8Avx2, NS + "." + nameof(AttentionKernels.ScaledDotProductFlashI8AVX2),
        SharpMindConfig.ValGqaFlashI8Fma, NS + "." + nameof(AttentionKernels.ScaledDotProductFlashI8FMA),
        SharpMindConfig.ValGqaFlashI8Scalar, NS + "." + nameof(AttentionKernels.ScaledDotProductFlashI8Scalar),
        SharpMindConfig.ValMqaFlashI8Avx2, NS + "." + nameof(AttentionKernels.ScaledDotProductFlashI8AVX2),
        SharpMindConfig.ValMqaFlashI8Fma, NS + "." + nameof(AttentionKernels.ScaledDotProductFlashI8FMA),
        SharpMindConfig.ValMqaFlashI8Scalar, NS + "." + nameof(AttentionKernels.ScaledDotProductFlashI8Scalar))]
    public abstract unsafe void ScaledDotProductI8(float* q, byte* kQuant, byte* vQuant, float* output,
        int seqLen, int kvLen, int headDim, float scale, bool causal,
        int qStride, int oStride, float alibiSlope, int windowSize);

    private unsafe void ScaledDotProductForQuantized(QuantDType quantKind,
        float* q, byte* kQuant, byte* vQuant, float* output,
        int seqLen, int kvLen, int headDim, float scale, bool causal,
        int qStride, int oStride, float alibiSlope, int windowSize)
    {
        switch (quantKind)
        {
            case QuantDType.Q4_0:
                ScaledDotProductQ4_0(q, kQuant, vQuant, output, seqLen, kvLen, headDim, scale, causal, qStride, oStride, alibiSlope, windowSize);
                break;
            case QuantDType.Q8_0:
                ScaledDotProductQ8_0(q, kQuant, vQuant, output, seqLen, kvLen, headDim, scale, causal, qStride, oStride, alibiSlope, windowSize);
                break;
            case QuantDType.F16:
                ScaledDotProductF16(q, kQuant, vQuant, output, seqLen, kvLen, headDim, scale, causal, qStride, oStride, alibiSlope, windowSize);
                break;
            case QuantDType.I8:
                ScaledDotProductI8(q, kQuant, vQuant, output, seqLen, kvLen, headDim, scale, causal, qStride, oStride, alibiSlope, windowSize);
                break;
            default:
                throw new NotSupportedException($"Quantized attention not supported for {quantKind}");
        }
    }

    protected AttentionLayer(ModelConfig config)
        : this(config, null, null)
    {
    }

    protected AttentionLayer(ModelConfig config, TransformerWeights.BlockWeights? weights, Dictionary<string, string>? mapping)
    {
        Config = config;
        int layerIndex = weights?.LayerIndex ?? 0;
        LayerIndex = layerIndex;
        HeadDim = config.HeadDimForLayer(layerIndex);
        int qDim = config.NumHeads * HeadDim;
        int kvDim = config.NumKvHeads * HeadDim;
        _gatedOutput = config.GatedAttentionOutput;
        _qScale = weights?.AttnQScale;
        int qProjDim = _gatedOutput ? 2 * qDim : qDim;

        // MLA reuses the K/V slots for its two projections (see the field block).
        int kvProjOut = config.IsMla ? config.KvLoraRank + config.MlaRopeHeadDim : kvDim;
        int vProjIn = config.IsMla ? config.KvLoraRank : config.HiddenDim;
        int vProjOut = config.IsMla ? config.NumHeads * (config.MlaNopeHeadDim + config.ValueDim) : kvDim;
        int oProjIn = config.IsMla ? config.NumHeads * config.ValueDim : qDim;

        var tm = weights?.TensorMeta;
        if (mapping != null)
        {
            Wq = LinearLayerFactory.Create("q_proj", config.HiddenDim, qProjDim, true,
                weights?.Wq, weights?.WqBias, tm?.GetValueOrDefault("RawWq").Dtype ?? QuantDType.F32, mapping);
            Wk = LinearLayerFactory.Create("k_proj", config.HiddenDim, kvProjOut, !Config.IsMla,
                weights?.Wk, Config.IsMla ? null : weights?.WkBias, tm?.GetValueOrDefault("RawWk").Dtype ?? QuantDType.F32, mapping);
            Wv = LinearLayerFactory.Create("v_proj", vProjIn, vProjOut, !Config.IsMla,
                weights?.Wv, Config.IsMla ? null : weights?.WvBias, tm?.GetValueOrDefault("RawWv").Dtype ?? QuantDType.F32, mapping);
            Wo = LinearLayerFactory.Create("o_proj", oProjIn, config.HiddenDim, true,
                weights?.Wo, weights?.WoBias, tm?.GetValueOrDefault("RawWo").Dtype ?? QuantDType.F32, mapping);
        }
        else
        {
            Wq = LinearLayerFactory.Create("q_proj", config.HiddenDim, qProjDim, true,
                weights?.Wq, weights?.WqBias, tm?.GetValueOrDefault("RawWq").Dtype ?? QuantDType.F32);
            Wk = LinearLayerFactory.Create("k_proj", config.HiddenDim, kvProjOut, !Config.IsMla,
                weights?.Wk, Config.IsMla ? null : weights?.WkBias, tm?.GetValueOrDefault("RawWk").Dtype ?? QuantDType.F32);
            Wv = LinearLayerFactory.Create("v_proj", vProjIn, vProjOut, !Config.IsMla,
                weights?.Wv, Config.IsMla ? null : weights?.WvBias, tm?.GetValueOrDefault("RawWv").Dtype ?? QuantDType.F32);
            Wo = LinearLayerFactory.Create("o_proj", oProjIn, config.HiddenDim, true,
                weights?.Wo, weights?.WoBias, tm?.GetValueOrDefault("RawWo").Dtype ?? QuantDType.F32);
        }
        if (config.HeadGatedAttention)
        {
            // The loader fills this tensor; allocate it even when the call site
            // (streaming inference) did not pre-allocate the block plane.
            if (weights is not null)
                weights.AttnGate ??= new Tensor<float>(config.HiddenDim, config.NumHeads);
            _headGate = mapping != null
                ? LinearLayerFactory.Create("attn_gate", config.HiddenDim, config.NumHeads, false,
                    weights?.AttnGate, null, QuantDType.F32, mapping)
                : LinearLayerFactory.Create("attn_gate", config.HiddenDim, config.NumHeads, false,
                    weights?.AttnGate, null, QuantDType.F32);
        }

        // Per-layer RoPE base: sliding-window models (Gemma-3/4) use a different
        // theta for windowed layers (10_000) vs full-attention layers (1_000_000).
        PositionalEncoder = config.PositionalEncoding switch
        {
            PositionalEncoding.NoPE => new NoPE(),
            PositionalEncoding.ALiBi => new AlibiEncoder(config.NumHeads),
            // RoPE positions are absolute conversation positions, not cache slots. A
            // sliding-window cache may only retain `EffectiveInferenceCacheLength` rows,
            // but positions keep counting up to the model's declared context, so the
            // table must span MaxSeqLen (it is only a few KB per layer).
            _ => new RoPE(HeadDim, config.MaxPosition, config.RopeThetaForLayer(layerIndex),
                 ropeDim: config.RopeDimForLayer(layerIndex), ropeScalingType: config.RopeScalingType,
                 ropeScalingFactor: config.RopeScalingFactor,
                 ropeOriginalContextLength: config.RopeOriginalContextLength,
                 lowFreqFactor: config.RopeLowFreqFactor,
                 highFreqFactor: config.RopeHighFreqFactor,
                 yarnLogMultiplier: config.RopeYarnLogMultiplier,
                 precomputedFreqs: config.PrecomputedRopeFreqs,
                 neoxStyle: UsesNeoxRope(config.Architecture),
                 freqFactors: config.IsSwaLayer(layerIndex) ? null : config.RopeFreqFactors),
        };

        // gemma4 normalises the value vectors with an unweighted RMSNorm before
        // they enter the KV cache (llama.cpp ggml_rms_norm on Vcur).
        if (config.RmsNormValue)
            _vNorm = new RmsNormLayer(HeadDim, config.NormEps);

        if (config.IsMla)
        {
            _kvLoraRank = config.KvLoraRank;
            _mlaRopeDim = config.MlaRopeHeadDim;
            _mlaNopeDim = config.MlaNopeHeadDim;
            _mlaVDim = config.ValueDim;
            _kvANorm = new RmsNormLayer(_kvLoraRank, config.NormEps, weights?.KvANormW, null);

            // The rope slice is its own encoder: MLA rotates only the 64-wide
            // tail of a 192-wide head, and a 64-wide encoder applied to that
            // slice is exactly ggml's ggml_rope_ext(n_dims = 64).
            _mlaRope = new RoPE(_mlaRopeDim, config.MaxPosition, config.RopeThetaForLayer(layerIndex),
                ropeDim: _mlaRopeDim, ropeScalingType: config.RopeScalingType,
                ropeScalingFactor: config.RopeScalingFactor,
                ropeOriginalContextLength: config.RopeOriginalContextLength,
                lowFreqFactor: config.RopeLowFreqFactor,
                highFreqFactor: config.RopeHighFreqFactor,
                neoxStyle: UsesNeoxRope(config.Architecture),
                yarnLogMultiplier: config.RopeYarnLogMultiplier);
        }
    }

    /// <summary>
    /// Which rotary convention a GGUF architecture expects. llama.cpp fixes this
    /// per architecture rather than storing it in the file: LLaMA-family models
    /// are converted with their Q/K weights permuted, so adjacent (2i, 2i+1)
    /// pairing reproduces HF's rotate_half; the architectures below are NOT
    /// permuted at conversion and need true NeoX (d, d + ropeDim/2) pairing.
    /// Getting this wrong leaves the model locally fluent but unable to use
    /// position - it repeats and cannot recall facts from earlier tokens.
    /// Unknown architectures keep the previous adjacent behaviour.
    /// </summary>
    public static bool UsesNeoxRope(string? architecture)
    {
        if (string.IsNullOrWhiteSpace(architecture)) return false;

        return architecture.ToLowerInvariant() switch
        {
            "qwen" or "qwen2" or "qwen2moe" or "qwen3" or "qwen35" or "qwen35moe" or "qwen3moe" or "sensenova_loop" => true,
            "qwen3vl" or "qwen3vlmoe" => true,
            "gemma" or "gemma2" or "gemma3" or "gemma3n" or "gemma4" => true,
            "phi2" or "phi3" => true,
            "stablelm" or "gptneox" or "starcoder2" or "olmo2" or "nemotron" or "exaone" => true,
            "lfm2" => true,
            _ => false,
        };
    }

    public void SetWeights(TransformerWeights.BlockWeights weights)
    {
        InvalidateFusedQkv();
        // Restore individual Q/K/V layers for fast quantized forward path
        if (weights.Wq != null) Wq.ReplaceWeights(weights.Wq, weights.WqBias);
        else if (weights.WqBias != null) Wq.ReplaceBias(weights.WqBias);
        Wq.SetRawWeight(weights.RawWq);
        Wq.RawReleaseCallback = weights.ReleaseRawSource;
        if (weights.Wk != null) Wk.ReplaceWeights(weights.Wk, Config.IsMla ? null : weights.WkBias);
        else if (!Config.IsMla && weights.WkBias != null) Wk.ReplaceBias(weights.WkBias);
        Wk.SetRawWeight(weights.RawWk);
        Wk.RawReleaseCallback = weights.ReleaseRawSource;
        if (weights.Wv != null) Wv.ReplaceWeights(weights.Wv, Config.IsMla ? null : weights.WvBias);
        else if (!Config.IsMla && weights.WvBias != null) Wv.ReplaceBias(weights.WvBias);
        Wv.SetRawWeight(weights.RawWv);
        Wv.RawReleaseCallback = weights.ReleaseRawSource;

        if (weights.Wo != null) Wo.ReplaceWeights(weights.Wo, Config.IsMla ? null : weights.WoBias);
        else if (!Config.IsMla && weights.WoBias != null) Wo.ReplaceBias(weights.WoBias);
        Wo.SetRawWeight(weights.RawWo);
        Wo.RawReleaseCallback = weights.ReleaseRawSource;

        // Per-head Q/K normalization (Qwen3)
        _qScale = weights.AttnQScale ?? _qScale;
        if (weights.QNormW != null)
        {
            _qNorm?.Dispose();
            _qNorm = new RmsNormLayer(HeadDim, Config.NormEps, weights.QNormW, null);
        }
        if (weights.KNormW != null)
        {
            _kNorm?.Dispose();
            _kNorm = new RmsNormLayer(HeadDim, Config.NormEps, weights.KNormW, null);
        }

        // MLA's latent norm (attn_kv_a_norm). Like the per-head Q/K norms it is
        // always float and lives on the layer, not in the projection.
        if (weights.KvANormW != null)
        {
            _kvANorm?.Dispose();
            _kvANorm = new RmsNormLayer(_kvLoraRank, Config.NormEps, weights.KvANormW, null);
        }

    }

    public void LoadWeights(string name, ReadOnlySpan<float> data)
    {
        bool isBias = name.EndsWith(".bias", StringComparison.OrdinalIgnoreCase);

        // Q/K norm must be checked BEFORE the broader attn_q/attn_k checks
        if (name.Contains("attn_q_norm", StringComparison.OrdinalIgnoreCase))
        {
            _qNorm?.LoadWeight(data);
            return;
        }
        if (name.Contains("attn_k_norm", StringComparison.OrdinalIgnoreCase))
        {
            _kNorm?.LoadWeight(data);
            return;
        }
        // MLA's three tensors, before the plain attn_k branch: attn_kv_a_mqa and
        // attn_kv_b both contain "attn_k".
        if (name.Contains("attn_kv_a_norm", StringComparison.OrdinalIgnoreCase))
        {
            _kvANorm?.LoadWeight(data);
            return;
        }
        if (name.Contains("attn_kv_a_mqa", StringComparison.OrdinalIgnoreCase))
        {
            if (!isBias) Wk.LoadWeightTransposed(data);
            return;
        }
        if (name.Contains("attn_kv_b", StringComparison.OrdinalIgnoreCase))
        {
            // MLA reads kv_b a head at a time (absorb, expand, value readout), so
            // it is stored head-major rather than as the plain [in, out] matrix.
            if (isBias) return;
            if (!Config.IsMla)
                throw new NotSupportedException(
                    "attn_kv_b is a Multi-head Latent Attention tensor, but this model is not MLA.");
            MlaKvBLayout.Pack(data, _kvLoraRank, Config.NumHeads, Wv.OutFeatures / Config.NumHeads, Wv.Weight.Data);
            return;
        }
        if (name.Contains("attn_gate", StringComparison.OrdinalIgnoreCase))
        {
            if (!isBias) _headGate?.LoadWeightTransposed(data);
            return;
        }
        if (name.Contains("attn_q", StringComparison.OrdinalIgnoreCase) || name.Contains("q_proj", StringComparison.OrdinalIgnoreCase))
        {
            if (isBias) Wq.LoadBias(data);
            else Wq.LoadWeightTransposed(data);
        }
        else if (name.Contains("attn_k", StringComparison.OrdinalIgnoreCase) || name.Contains("k_proj", StringComparison.OrdinalIgnoreCase))
        {
            if (isBias) Wk.LoadBias(data);
            else Wk.LoadWeightTransposed(data);
        }
        else if (name.Contains("attn_v", StringComparison.OrdinalIgnoreCase) || name.Contains("v_proj", StringComparison.OrdinalIgnoreCase))
        {
            if (isBias) Wv.LoadBias(data);
            else Wv.LoadWeightTransposed(data);
        }
        else if (name.Contains("attn_output", StringComparison.OrdinalIgnoreCase) || name.Contains("attn_o.", StringComparison.OrdinalIgnoreCase) ||
                 name.Contains("o_proj", StringComparison.OrdinalIgnoreCase) || name.Contains("out_proj", StringComparison.OrdinalIgnoreCase))
        {
            if (isBias) Wo.LoadBias(data);
            else Wo.LoadWeightTransposed(data);
        }
    }

    public bool SetRawWeight(string weightName, byte[] rawData, QuantDType _)
    {
        bool isBias = weightName.EndsWith(".bias", StringComparison.OrdinalIgnoreCase);
        if (isBias) return false;

        // MLA projections are read as floats (the absorbed decode needs kv_b as a
        // matrix), same rule as Q/K/V below.
        if (weightName.Contains("attn_kv_a", StringComparison.OrdinalIgnoreCase) ||
            weightName.Contains("attn_kv_b", StringComparison.OrdinalIgnoreCase))
            return false;

        // Q/K norm is always loaded as float - skip quantized path
        if (weightName.Contains("attn_q_norm", StringComparison.OrdinalIgnoreCase) ||
            weightName.Contains("attn_k_norm", StringComparison.OrdinalIgnoreCase))
            return false;

        // Force dequantization for Q, K, V
        if (weightName.Contains("attn_q", StringComparison.OrdinalIgnoreCase) || weightName.Contains("q_proj", StringComparison.OrdinalIgnoreCase) ||
            weightName.Contains("attn_k", StringComparison.OrdinalIgnoreCase) || weightName.Contains("k_proj", StringComparison.OrdinalIgnoreCase) ||
            weightName.Contains("attn_v", StringComparison.OrdinalIgnoreCase) || weightName.Contains("v_proj", StringComparison.OrdinalIgnoreCase))
            return false;
            
        if (weightName.Contains("attn_output", StringComparison.OrdinalIgnoreCase) || weightName.Contains("attn_o.", StringComparison.OrdinalIgnoreCase) ||
            weightName.Contains("o_proj", StringComparison.OrdinalIgnoreCase) || weightName.Contains("out_proj", StringComparison.OrdinalIgnoreCase))
        {
            Wo.SetRawWeight(rawData);
            return true;
        }
        return false;
    }

    [PuzzleCornerPiece(SharpMindConfig.KeyAttention,
        SharpMindConfig.ValMhaAvx2, NS + "." + nameof(AttentionKernels.ScaledDotProductAVX2),
        SharpMindConfig.ValMhaFma, NS + "." + nameof(AttentionKernels.ScaledDotProductFMA),
        SharpMindConfig.ValMhaScalar, NS + "." + nameof(AttentionKernels.ScaledDotProductScalar),
        SharpMindConfig.ValMhaFlashAvx2, NS + "." + nameof(AttentionKernels.ScaledDotProductFlashAVX2),
        SharpMindConfig.ValMhaFlashFma, NS + "." + nameof(AttentionKernels.ScaledDotProductFlashFMA),
        SharpMindConfig.ValMhaFlashScalar, NS + "." + nameof(AttentionKernels.ScaledDotProductFlashScalar),
        SharpMindConfig.ValGqaAvx2, NS + "." + nameof(AttentionKernels.ScaledDotProductAVX2),
        SharpMindConfig.ValGqaFma, NS + "." + nameof(AttentionKernels.ScaledDotProductFMA),
        SharpMindConfig.ValGqaScalar, NS + "." + nameof(AttentionKernels.ScaledDotProductScalar),
        SharpMindConfig.ValGqaFlashAvx2, NS + "." + nameof(AttentionKernels.ScaledDotProductFlashAVX2),
        SharpMindConfig.ValGqaFlashFma, NS + "." + nameof(AttentionKernels.ScaledDotProductFlashFMA),
        SharpMindConfig.ValGqaFlashScalar, NS + "." + nameof(AttentionKernels.ScaledDotProductFlashScalar),
        SharpMindConfig.ValMqaAvx2, NS + "." + nameof(AttentionKernels.ScaledDotProductAVX2),
        SharpMindConfig.ValMqaFma, NS + "." + nameof(AttentionKernels.ScaledDotProductFMA),
        SharpMindConfig.ValMqaScalar, NS + "." + nameof(AttentionKernels.ScaledDotProductScalar),
        SharpMindConfig.ValMqaFlashAvx2, NS + "." + nameof(AttentionKernels.ScaledDotProductFlashAVX2),
        SharpMindConfig.ValMqaFlashFma, NS + "." + nameof(AttentionKernels.ScaledDotProductFlashFMA),
        SharpMindConfig.ValMqaFlashScalar, NS + "." + nameof(AttentionKernels.ScaledDotProductFlashScalar))]
    public abstract unsafe void ScaledDotProduct(float* q, float* k, float* v, float* o, int seqLen, int kvLen, int headDim, float scale, bool causal, int qStride, int oStride, float alibiSlope, int windowSize);

    /// <summary>
    /// Applies the positional encoding to a <c>[Batch, SeqLen, Heads, HeadDim]</c>
    /// tensor. A row-positioned cache (batched decode) supplies one start
    /// position per row; otherwise the single <paramref name="positionOffset"/>
    /// applies to every row, which is the uniform prefill/decode case.
    /// </summary>
    private void ApplyPositions(Tensor<float> x, int positionOffset, IKVCache? cache)
        => ApplyPositions(PositionalEncoder, x, positionOffset, cache);

    private static void ApplyPositions(PositionalEncoder encoder, Tensor<float> x, int positionOffset, IKVCache? cache)
    {
        if (cache is IRowPositionedKvCache rows && x.Shape[0] > 0)
        {
            int batch = x.Shape[0];
            Span<int> positions = batch <= 64 ? stackalloc int[batch] : new int[batch];
            for (int b = 0; b < batch; b++)
                positions[b] = rows.PositionForRow(b);
            encoder.ApplyBatched(x, positions);
            return;
        }

        encoder.ApplyBatched(x, positionOffset);
    }

    public Tensor<float> Forward( Tensor<float> x, int positionOffset = 0, bool causal = true, IKVCache? cache = null, Core.Memory.IWorkspace? workspace = null, int windowSize = 0)
    {        ThrowIfDisposed();
        if (Config.IsMla)
            return ForwardMla(x, positionOffset, causal, cache, workspace);
        int batch = x.Shape[0];
        int seqLen = x.Shape[1];
        int hidden = x.Shape[2];
        int numH = Config.NumHeads;
        int numKv = Config.NumKvHeads;
        int headDim = HeadDim;
        int qDim = numH * headDim;
        int kvDim = numKv * headDim;
        // gemma4 scales the attention logits by 1.0 (Config.AttentionScale);
        // every other model uses the usual 1/sqrt(headDim).
        float scale = Config.AttentionScale ?? 1f / MathF.Sqrt(headDim);

        // Individual Q, K, V projections (each uses quantized forward path when available).
        // Qwen3.5's full-attention layers fuse the output gate into the Q projection:
        // attn_q emits [query | gate] interleaved per head. Split it back into the
        // query (which goes through Q-norm/RoPE/attention) and the gate (applied by
        // sigmoid to the attention result before the output projection).
        Tensor<float> qProjected;
        Tensor<float> k;
        Tensor<float> v;
        if (!TryFusedQkv(x, workspace, batch, seqLen, out qProjected, out k, out v))
        {
            qProjected = Wq.Forward(x, workspace);
            Tensor<float>? kTmp = null, vTmp = null;
            try
            {
                kTmp = Wk.Forward(x, workspace);
                vTmp = Wv.Forward(x, workspace);
            }
            catch
            {
                qProjected.Dispose();
                kTmp?.Dispose();
                vTmp?.Dispose();
                throw;
            }
            k = kTmp!;
            v = vTmp!;
        }
        using var qProjectedOwner = qProjected;
        using var kOwner = k;
        using var vOwner = v;
        using var qSplit = _gatedOutput
            ? SliceInterleavedHeads(qProjected, batch, seqLen, numH, headDim)
            : null;
        Tensor<float> q = qSplit ?? qProjected;

        // gemma4 RMS-normalises the value vectors (no learned weight) before they
        // are cached. Reshape to [batch*seqLen*numKv, headDim] so the norm acts
        // over headDim, then use the normed tensor everywhere V is consumed.
        using var vNormInput = _vNorm is null ? null : v.Reshape(batch * seqLen * numKv, headDim);
        using var vNormed = _vNorm?.Forward(vNormInput!, workspace);
        var vForAttn = (Tensor<float>?)vNormed ?? v;


        // Apply per-head Q/K normalization (Qwen3):
        // Reshape to [batch*seqLen*nHeads, headDim] so NormLayer normalizes along headDim.
        // Forward always allocates a new tensor; using var disposes it at scope exit.
        // The normed tensor is 2D [totalHeads, headDim]; reshape at use sites below.
        // DEBUG: ForceBypassQKNorm skips normalization to isolate norm-related issues.
        // ZONOS3's QK norm is weightless; Q additionally carries a per-head
        // scale from attn_q_norm [headDim, heads].
        Tensor<float>? qScaled = null;
        Tensor<float>? kScaled = null;
        if (_qScale is not null)
        {
            qScaled = RmsNormHeads(q, numH, headDim, 1e-6f);
            ApplyHeadScaleInPlace(qScaled, _qScale, numH, headDim);
            kScaled = RmsNormHeads(k, numKv, headDim, 1e-6f);
        }
        using var qScaledOwner = qScaled;
        using var kScaledOwner = kScaled;

        using var qNormInput = _qNorm is null ? null : q.Reshape(batch * seqLen * numH, headDim);
        using var kNormInput = _kNorm is null ? null : k.Reshape(batch * seqLen * numKv, headDim);
        using var qNormed = _qNorm?.Forward(qNormInput!, workspace);
        using var kNormed = _kNorm?.Forward(kNormInput!, workspace);

        // Use normed tensors where available, fall back to raw projections
        var qForAttn = (Tensor<float>?)qScaled ?? qNormed ?? q;
        var kForAttn = (Tensor<float>?)kScaled ?? kNormed ?? k;

        using var qr = qForAttn.Reshape(batch, seqLen, numH, headDim);
        using var kr = kForAttn.Reshape(batch, seqLen, numKv, headDim);
        var tRope = DecodeProfiler.Begin();
        ApplyPositions(qr, positionOffset, cache);
        ApplyPositions(kr, positionOffset, cache);
        DecodeProfiler.Mark(DecodeStage.Rope, tRope);

        // Use the (possibly normed) K and V for cache storage. A KV-sharing
        // layer (gemma4) does not own the cache it was handed - the arch passes
        // it the source layer's cache so attention can read that layer's keys
        // and values - so it must not append its own.
        if (cache != null && Config.HasOwnKv(LayerIndex))
        {
            var tKv = DecodeProfiler.Begin();
            // The weightless QK norm (ZONOS3) is applied in kScaled, so the cache must
            // hold that tensor: caching the raw K would skip the per-head norm on every
            // subsequent step and make the prefill keys inconsistent with the queries.
            using var kCache = kScaled is null ? kNormed?.Reshape(batch, seqLen, kvDim) : null;
            cache.Update(kScaled ?? (Tensor<float>?)kCache ?? k, vForAttn, numKv, headDim);
            DecodeProfiler.Mark(DecodeStage.Kv, tKv);
        }

        Tensor<float> output = workspace != null
            ? workspace.Rent<float>([batch, seqLen, qDim])
            : new Tensor<float>(batch, seqLen, qDim);
        int effectiveKvLen = cache != null ? cache.Length : seqLen;

        var tScores = DecodeProfiler.Begin();
        {
            int qStride = numH * headDim;
            int oStride = qDim;

            // Grouped-query schedule: one work unit per (batch, KV head). Its query
            // heads share that KV head's K/V, so the unit reads (or, for a
            // non-contiguous cache, copies) K/V once and runs every query head of the
            // group against it. The old per-query-head schedule re-read and re-copied
            // the same K/V once per query head. Each head still runs the same kernel
            // on the same inputs, so the output is bit-identical.
            // Falls back to one unit per query head when the groups do not tile the heads evenly.
            int kvGroupSize = Config.KvGroupSize;
            bool grouped = kvGroupSize > 0 && numKv * kvGroupSize == numH;
            int totalHeads = batch * numH;
            int units = grouped ? batch * numKv : totalHeads;

            // Pre-allocate temporary buffers for non-contiguous caches (one slot per unit)
            // to avoid race conditions in Parallel.For. F16 caches also use a float scratch
            // per unit: one widening pass serves every query head in the GQA group (and every
            // query row in prefill) before the regular float flash-attention kernel runs.
            bool f16Cache = cache is { IsQuantized: true } && cache.QuantKind == QuantDType.F16;
            Tensor<float>? allTempK = null;
            Tensor<float>? allTempV = null;
            if (cache is not { IsContiguous: true } || f16Cache)
            {
                allTempK = workspace != null
                    ? workspace.Rent<float>([units, effectiveKvLen, headDim])
                    : new Tensor<float>(units, effectiveKvLen, headDim);
                allTempV = workspace != null
                    ? workspace.Rent<float>([units, effectiveKvLen, headDim])
                    : new Tensor<float>(units, effectiveKvLen, headDim);
            }

            void DoUnit(int u)
            {
                int b, kvHead, hFirst, hCount;
                if (grouped)
                {
                    b = u / numKv;
                    kvHead = u % numKv;
                    hFirst = kvHead * kvGroupSize;
                    hCount = kvGroupSize;
                }
                else
                {
                    b = u / numH;
                    hFirst = u % numH;
                    kvHead = hFirst / Config.KvGroupSize;
                    hCount = 1;
                }

                unsafe
                {
                    if (qr is null) throw new NullReferenceException($"[DoUnit u={u}] qr is null");
                    if (output is null) throw new NullReferenceException($"[DoUnit u={u}] output is null");

                    // Per-row cache length: batched decodes mix sequences at
                    // different positions, and each row attends over exactly its
                    // own history. Single-row caches report their one length.
                    int kvLen = cache != null ? cache.LengthForRow(b) : seqLen;

                    // Per-head pointers into the query and output buffers.
                    float AlibiFor(int h) => PositionalEncoder is AlibiEncoder alibi ? alibi.Slopes[h] : 0f;

                    if (f16Cache)
                    {
                        float* pK = allTempK!.DataPtr + (long)u * effectiveKvLen * headDim;
                        float* pV = allTempV!.DataPtr + (long)u * effectiveKvLen * headDim;
                        F16KVCache.WidenRows(cache.GetQuantizedKeyPtr(b, 0, kvHead), pK, kvLen, headDim);
                        F16KVCache.WidenRows(cache.GetQuantizedValuePtr(b, 0, kvHead), pV, kvLen, headDim);
                        for (int h = hFirst; h < hFirst + hCount; h++)
                        {
                            float* pQ = qr.DataPtr + (long)(b * seqLen * numH + h) * headDim;
                            float* pO = output.DataPtr + (long)(b * seqLen * qDim + h * headDim);
                            ScaledDotProduct(pQ, pK, pV, pO, seqLen, kvLen, headDim, scale, causal, qStride, oStride, AlibiFor(h), windowSize);
                        }
                    }
                    else if (cache is { IsQuantized: true })
                    {
                        byte* qK = cache.GetQuantizedKeyPtr(b, 0, kvHead);
                        byte* qV = cache.GetQuantizedValuePtr(b, 0, kvHead);
                        for (int h = hFirst; h < hFirst + hCount; h++)
                        {
                            float* pQ = qr.DataPtr + (long)(b * seqLen * numH + h) * headDim;
                            float* pO = output.DataPtr + (long)(b * seqLen * qDim + h * headDim);
                            ScaledDotProductForQuantized(cache.QuantKind, pQ, qK, qV,
                                pO, seqLen, kvLen, headDim, scale, causal, qStride, oStride, AlibiFor(h), windowSize);
                        }
                    }
                    else if (cache is { IsContiguous: true })
                    {
                        float* pK = cache.GetKeyPtr(b, 0, kvHead);
                        float* pV = cache.GetValuePtr(b, 0, kvHead);
                        if (pK == null) throw new NullReferenceException($"[DoUnit u={u}] pK is null (cache type={cache.GetType().Name}, pos={cache.Length}, kvHead={kvHead})");
                        if (pV == null) throw new NullReferenceException($"[DoUnit u={u}] pV is null (cache type={cache.GetType().Name}, pos={cache.Length}, kvHead={kvHead})");
                        for (int h = hFirst; h < hFirst + hCount; h++)
                        {
                            float* pQ = qr.DataPtr + (long)(b * seqLen * numH + h) * headDim;
                            float* pO = output.DataPtr + (long)(b * seqLen * qDim + h * headDim);
                            ScaledDotProduct(pQ, pK, pV, pO, seqLen, kvLen, headDim, scale, causal, qStride, oStride, AlibiFor(h), windowSize);
                        }
                    }
                    else
                    {
                        // Copy this unit's K/V once; every query head in the group reuses it.
                        float* pK = allTempK!.DataPtr + (long)u * effectiveKvLen * headDim;
                        float* pV = allTempV!.DataPtr + (long)u * effectiveKvLen * headDim;

                        if (cache != null)
                        {
                            for (int s = 0; s < kvLen; s++)
                            {
                                float* srcK = cache.GetKeyPtr(b, s, kvHead);
                                float* srcV = cache.GetValuePtr(b, s, kvHead);
                                Unsafe.CopyBlock(pK + (long)s * headDim, srcK, (uint)(headDim * sizeof(float)));
                                Unsafe.CopyBlock(pV + (long)s * headDim, srcV, (uint)(headDim * sizeof(float)));
                            }
                        }
                        else
                        {
                            for (int s = 0; s < kvLen; s++)
                            {
                                float* srcK = kr.DataPtr + (long)((b * seqLen + s) * numKv + kvHead) * headDim;
                                float* srcV = vForAttn.DataPtr + (long)(b * seqLen * kvDim + s * kvDim + kvHead * headDim);
                                Unsafe.CopyBlock(pK + (long)s * headDim, srcK, (uint)(headDim * sizeof(float)));
                                Unsafe.CopyBlock(pV + (long)s * headDim, srcV, (uint)(headDim * sizeof(float)));
                            }
                        }

                        for (int h = hFirst; h < hFirst + hCount; h++)
                        {
                            float* pQ = qr.DataPtr + (long)(b * seqLen * numH + h) * headDim;
                            float* pO = output.DataPtr + (long)(b * seqLen * qDim + h * headDim);
                            ScaledDotProduct(pQ, pK, pV, pO, seqLen, kvLen, headDim, scale, causal, qStride, oStride, AlibiFor(h), windowSize);
                        }
                    }
                }
            }

            // Parallelise on total work, not head count.
            //
            // The old guard was `totalHeads <= 16`, which kept every model with
            // 16 or fewer heads single-threaded - precisely the common case.
            // Qwen2-0.5B has 14, so its attention ran on one core of sixteen
            // while the projections around it used all of them. Head count says
            // nothing about cost: 14 heads over a 1691-entry cache is 24x the
            // work of 20 heads over a 32-entry one.
            //
            // Threshold measured on 16-core Zen 5, headDim 64, contiguous cache,
            // sweeping kvLen at seqLen 1 (serial time / parallel time):
            //     work  28.7K -> 0.88x   Parallel.For overhead still dominates
            //     work  57.3K -> 1.35x
            //     work   115K -> 1.54x
            //     work   459K -> 2.10x
            // Break-even is near 40K; 65536 sits clear of it on the winning side
            // and costs at most a few microseconds per layer below that.
            //
            // Speedup saturates around 2x at decode because MQA/GQA has every
            // head reading the same one or two K/V tensors, so the head loop is
            // bandwidth-bound long before it is core-bound. Prefill, which
            // reuses each K/V row across seqLen queries, reaches 4.6x.
            const long MinWorkForParallelHeads = 65_536;
            long attnWork = (long)totalHeads * seqLen * effectiveKvLen * headDim;

            if (units > 1 && attnWork >= MinWorkForParallelHeads)
            {
                ParallelWork.For(0, units, DoUnit);
            }
            else
            {
                for (int u = 0; u < units; u++) DoUnit(u);
            }

            allTempK?.Dispose();
            allTempV?.Dispose();
        }
        DecodeProfiler.Mark(DecodeStage.Scores, tScores);

        if (_gatedOutput)
            ApplyInterleavedSigmoidGateInPlace(output, qProjected, batch, seqLen, numH, headDim);

        if (_headGate is not null)
        {
            using var gate = _headGate.Forward(x, workspace);
            ApplyHeadGateInPlace(output, gate, batch, seqLen, numH, headDim);
        }

        var projected = Wo.Forward(output, workspace);
        output.Dispose();
        return projected;
    }

    /// <summary>Applies LFM3's per-head sigmoid gate to the attention output.</summary>
    private static void ApplyHeadGateInPlace(
        Tensor<float> output,
        Tensor<float> gate,
        int batch,
        int seqLen,
        int heads,
        int headDim)
    {
        int dim = heads * headDim;
        var o = output.Data;
        var g = gate.Data;
        for (int b = 0; b < batch; b++)
        {
            for (int s = 0; s < seqLen; s++)
            {
                int row = b * seqLen + s;
                for (int h = 0; h < heads; h++)
                {
                    float sigmoid = 1f / (1f + MathF.Exp(-g[row * heads + h]));
                    int start = row * dim + h * headDim;
                    for (int d = 0; d < headDim; d++)
                        o[start + d] *= sigmoid;
                }
            }
        }
    }

    /// <summary>
    /// Extracts one head-sized slice from an interleaved fused Q projection of shape
    /// [batch, seq, heads * 2 * headDim] (per head: [query | gate]). The result is a
    /// contiguous [batch, seq, heads * headDim] tensor.
    /// </summary>
    private static Tensor<float> SliceInterleavedHeads(
        Tensor<float> fused, int batch, int seqLen, int heads, int headDim)
    {
        int dim = heads * headDim;
        var result = new Tensor<float>(batch, seqLen, dim);
        var src = fused.Data;
        var dst = result.Data;
        int fusedStride = 2 * dim;
        for (int b = 0; b < batch; b++)
        {
            for (int s = 0; s < seqLen; s++)
            {
                int srcRow = (b * seqLen + s) * fusedStride;
                int dstRow = (b * seqLen + s) * dim;
                for (int h = 0; h < heads; h++)
                {
                    src.Slice(srcRow + h * 2 * headDim, headDim)
                       .CopyTo(dst.Slice(dstRow + h * headDim, headDim));
                }
            }
        }
        return result;
    }

    /// <summary>
    /// Multiplies the contiguous attention output [B, S, heads*headDim] by
    /// sigmoid of the gate half of the interleaved Q projection, without
    /// materialising a second gate tensor.
    /// </summary>
    private static void ApplyInterleavedSigmoidGateInPlace(
        Tensor<float> values, Tensor<float> fused, int batch, int seqLen, int heads, int headDim)
    {
        var v = values.Data;
        var g = fused.Data;
        int dim = heads * headDim;
        int fusedStride = 2 * dim;
        for (int b = 0; b < batch; b++)
        {
            for (int s = 0; s < seqLen; s++)
            {
                int srcRow = (b * seqLen + s) * fusedStride + headDim;
                int dstRow = (b * seqLen + s) * dim;
                for (int h = 0; h < heads; h++)
                {
                    int gateRow = srcRow + h * 2 * headDim;
                    int outRow = dstRow + h * headDim;
                    for (int d = 0; d < headDim; d++)
                        v[outRow + d] *= 1f / (1f + MathF.Exp(-g[gateRow + d]));
                }
            }
        }
    }


    /// <summary>
    /// Multi-head Latent Attention forward.
    ///
    /// <para>Per token: <c>q = Wq(x)</c> splits into per-head nope and rope
    /// slices; <c>kv_a = Wk(x)</c> splits into the 512-wide latent and a
    /// 64-wide shared rope key; the latent is RMS-normalised, the rope slices
    /// rotate, and the latent (normed, with its rope key appended) is what the
    /// cache stores. Keys and values are rebuilt from that latent only for
    /// prefill - decode absorbs <c>kv_b</c> into the query instead and never
    /// materialises a per-head key or value at all.</para>
    /// </summary>
    private unsafe Tensor<float> ForwardMla(Tensor<float> x, int positionOffset, bool causal, IKVCache? cache, Core.Memory.IWorkspace? workspace)
    {
        int batch = x.Shape[0];
        int seqLen = x.Shape[1];
        int heads = Config.NumHeads;
        int nope = _mlaNopeDim;
        int rope = _mlaRopeDim;
        int vDim = _mlaVDim;
        int kvLora = _kvLoraRank;
        int latentDim = kvLora + rope;
        float scale = Config.AttentionScale ?? 1f / MathF.Sqrt(nope + rope);

        // llama.cpp pre-scales MLA's kq_scale by mscale², where
        //   attn_org = attn_factor * (1 + 0.1 ln factor)
        //   mscale   = attn_org * (1 + 0.1 * yarn_log_multiplier * ln factor)
        // (llama-model/deepseek2.cpp, [TAG_DEEPSEEK2_YARN_LOG_MUL_FIX]). The GGUF
        // stores yarn_log_multiplier already divided by 0.1 (0.0707 = 0.1 x
        // DeepSeek's 0.707) and llama.cpp's 0.1 above puts it back, so the
        // product is plain `logMul * ln factor`: 1.2608 at factor 40, not the
        // 1.0261 the literal formula suggests. The rope tables themselves are
        // plain cos/sin (RoPE.YarnMscale cancels llama's yarn_attn_factor the
        // same way ggml's rope_yarn does), so this pre-scale is the only place
        // the mscale² temperature is applied.
        if (Config.RopeScalingFactor is { } yarnFactor && yarnFactor > 1f
            && Config.RopeYarnLogMultiplier is { } logMul && logMul > 0f)
        {
            float mscale = 1f + logMul * MathF.Log(yarnFactor);
            scale *= mscale * mscale;
        }

        var tProj = DecodeProfiler.Begin();
        using var qProj = Wq.Forward(x, workspace);   // [B,S,heads x (nope|rope)]
        using var kvA = Wk.Forward(x, workspace);     // [B,S,latentDim]
        DecodeProfiler.Mark(DecodeStage.Kernel, tProj);

        using var cKv = new Tensor<float>(batch, seqLen, kvLora);
        using var kRope = new Tensor<float>(batch, seqLen, rope);
        using var qNope = new Tensor<float>(batch, seqLen, heads, nope);
        using var qRope = new Tensor<float>(batch, seqLen, heads, rope);

        int qkDim = nope + rope;
        for (int b = 0; b < batch; b++)
        {
            for (int s = 0; s < seqLen; s++)
            {
                float* qRow = qProj.DataPtr + ((long)b * seqLen + s) * (heads * qkDim);
                float* kvRow = kvA.DataPtr + ((long)b * seqLen + s) * latentDim;
                float* cRow = cKv.DataPtr + ((long)b * seqLen + s) * kvLora;
                float* kRRow = kRope.DataPtr + ((long)b * seqLen + s) * rope;

                Buffer.MemoryCopy(kvRow, cRow, (long)kvLora * sizeof(float), (long)kvLora * sizeof(float));
                Buffer.MemoryCopy(kvRow + kvLora, kRRow, (long)rope * sizeof(float), (long)rope * sizeof(float));

                for (int h = 0; h < heads; h++)
                {
                    float* qh = qRow + (long)h * qkDim;
                    float* nRow = qNope.DataPtr + (((long)b * seqLen + s) * heads + h) * nope;
                    float* rRow = qRope.DataPtr + (((long)b * seqLen + s) * heads + h) * rope;
                    Buffer.MemoryCopy(qh, nRow, (long)nope * sizeof(float), (long)nope * sizeof(float));
                    Buffer.MemoryCopy(qh + nope, rRow, (long)rope * sizeof(float), (long)rope * sizeof(float));
                }
            }
        }

        var tNorm = DecodeProfiler.Begin();
        using var cKvNorm = _kvANorm!.Forward(cKv, workspace);
        DecodeProfiler.Mark(DecodeStage.Norm, tNorm);

        var tRope = DecodeProfiler.Begin();
        using (var kRopeView = kRope.Reshape(batch, seqLen, 1, rope))
            ApplyPositions(_mlaRope!, kRopeView, positionOffset, cache);
        ApplyPositions(_mlaRope!, qRope, positionOffset, cache);
        DecodeProfiler.Mark(DecodeStage.Rope, tRope);

        // Cache the latent: normed 512-wide part followed by the rotated 64-wide
        // shared rope key. Nothing else is stored per position.
        using var latent = new Tensor<float>(batch, seqLen, latentDim);
        for (int b = 0; b < batch; b++)
        {
            for (int s = 0; s < seqLen; s++)
            {
                float* dst = latent.DataPtr + ((long)b * seqLen + s) * latentDim;
                float* cRow = cKvNorm.DataPtr + ((long)b * seqLen + s) * kvLora;
                float* kRRow = kRope.DataPtr + ((long)b * seqLen + s) * rope;
                Buffer.MemoryCopy(cRow, dst, (long)kvLora * sizeof(float), (long)kvLora * sizeof(float));
                Buffer.MemoryCopy(kRRow, dst + kvLora, (long)rope * sizeof(float), (long)rope * sizeof(float));
            }
        }

        if (cache != null && Config.HasOwnKv(LayerIndex))
            cache.Update(latent, latent, 1, latentDim);

        // Every position the queries may attend to, as latents. With a cache
        // each row's history sits contiguously at that row's slot, so read it
        // in place — ragged rows cost nothing extra, and each row reports its
        // own length. Without a cache this batch is all there is.
        int rows = cache?.Length ?? seqLen;

        using var output = new Tensor<float>(batch, seqLen, heads * vDim);
        var sw = System.Buffers.ArrayPool<float>.Shared;
        float[] probs = sw.Rent(rows + 8);
        float[] qAbs = sw.Rent(kvLora);
        float[] outLatent = sw.Rent(kvLora);
        var tAttn = DecodeProfiler.Begin();
        try
        {
            fixed (float* probsPtr = probs)
            fixed (float* qAbsPtr = qAbs)
            fixed (float* outLatentPtr = outLatent)
            {
                float* w = Wv.Weight.DataPtr;

                float* LatentsFor(int b, out int rowsB)
                {
                    if (cache is null)
                    {
                        rowsB = seqLen;
                        return latent.DataPtr + (long)b * seqLen * latentDim;
                    }
                    rowsB = cache.LengthForRow(b);
                    return cache.GetKeyPtr(b, 0, 0);
                }

                if (seqLen == 1)
                {
                    // Decode: absorb kv_b into the query. One 512-dot per cached
                    // position instead of expanding 4096 values from it.
                    for (int b = 0; b < batch; b++)
                    {
                        float* latentsB = LatentsFor(b, out int rowsB);
                        MlaAttention.Decode(
                            qNope.DataPtr + (long)b * heads * nope,
                            qRope.DataPtr + (long)b * heads * rope,
                            qAbsPtr,
                            latentsB, rowsB, w,
                            kvLora, heads, nope, vDim, rope, scale,
                            probsPtr, outLatentPtr,
                            output.DataPtr + (long)b * heads * vDim);
                    }
                }
                else
                {
                    // Prefill: expand once per cached position and share it across
                    // the query rows.
                    using var kv = new Tensor<float>(batch, rows, heads * (nope + vDim));
                    for (int b = 0; b < batch; b++)
                    {
                        float* latentsB = LatentsFor(b, out int rowsB);
                        float* kvB = kv.DataPtr + (long)b * rows * heads * (nope + vDim);
                        MlaAttention.Expand(
                            latentsB, rowsB, w,
                            kvLora, heads, nope, vDim, rope,
                            kvB);

                        MlaAttention.Prefill(
                            qNope.DataPtr + (long)b * seqLen * heads * nope,
                            qRope.DataPtr + (long)b * seqLen * heads * rope,
                            seqLen,
                            latentsB,
                            kvB,
                            rowsB, kvLora, heads, nope, vDim, rope, scale,
                            probsPtr,
                            output.DataPtr + (long)b * seqLen * heads * vDim);
                    }
                }
            }
        }
        finally
        {
            sw.Return(probs);
            sw.Return(qAbs);
            sw.Return(outLatent);
        }
        DecodeProfiler.Mark(DecodeStage.Scores, tAttn);

        var tOut = DecodeProfiler.Begin();
        var result = Wo.Forward(output, workspace);
        DecodeProfiler.Mark(DecodeStage.Kernel, tOut);
        return result;
    }


    private static Tensor<float> RmsNormHeads(
        Tensor<float> x, int heads, int headDim, float eps)
    {
        int width = heads * headDim;
        int rows = x.ElementCount / width;
        var result = new Tensor<float>(x.Shape);
        var src = x.Data;
        var dst = result.Data;
        for (int r = 0; r < rows; r++)
        {
            int row = r * width;
            for (int h = 0; h < heads; h++)
            {
                int at = row + h * headDim;
                double sum = 0;
                for (int d = 0; d < headDim; d++) sum += src[at + d] * src[at + d];
                float inv = (float)(1.0 / Math.Sqrt(sum / headDim + eps));
                for (int d = 0; d < headDim; d++) dst[at + d] = src[at + d] * inv;
            }
        }
        return result;
    }

    private static void ApplyHeadScaleInPlace(
        Tensor<float> x, Tensor<float> scale, int heads, int headDim)
    {
        int width = heads * headDim;
        int rows = x.ElementCount / width;
        var data = x.Data;
        var s = scale.Data;
        for (int r = 0; r < rows; r++)
        {
            int row = r * width;
            for (int h = 0; h < heads; h++)
            {
                int at = row + h * headDim;
                for (int d = 0; d < headDim; d++)
                    data[at + d] *= s[d * heads + h];
            }
        }
    }

    public IEnumerable<Parameter> Parameters()
    {
        foreach (var p in Wq.Parameters()) yield return p;
        foreach (var p in Wk.Parameters()) yield return p;
        foreach (var p in Wv.Parameters()) yield return p;
        foreach (var p in Wo.Parameters()) yield return p;
        if (_qNorm != null) foreach (var p in _qNorm.Parameters()) yield return p;
        if (_kNorm != null) foreach (var p in _kNorm.Parameters()) yield return p;
        if (_kvANorm != null) foreach (var p in _kvANorm.Parameters()) yield return p;
    }

    private FusedQkvWide? GetFusedQkv()
    {
        var fused = Volatile.Read(ref _fusedQkv);
        if (fused is not null) return fused;
        lock (_fusedLock)
        {
            if (_fusedQkvTried) return _fusedQkv;
            _fusedQkvTried = true;
            if (Wq is InferenceLinearLayer q && Wk is InferenceLinearLayer k && Wv is InferenceLinearLayer v &&
                q.QuantDtype == k.QuantDtype && q.QuantDtype == v.QuantDtype &&
                q.TryPrepareWideFusion(out WideQkvPart qp) &&
                k.TryPrepareWideFusion(out WideQkvPart kp) &&
                v.TryPrepareWideFusion(out WideQkvPart vp))
            {
                _fusedQkv = FusedQkvWide.TryCreate(qp, kp, vp);
            }
            return _fusedQkv;
        }
    }

    private void InvalidateFusedQkv()
    {
        lock (_fusedLock)
        {
            _fusedQkv = null;
            _fusedQkvTried = false;
        }
    }

    private unsafe bool TryFusedQkv(Tensor<float> x, Core.Memory.IWorkspace? workspace, int batch, int seqLen,
        out Tensor<float> qOut, out Tensor<float> kOut, out Tensor<float> vOut)
    {
        qOut = null!;
        kOut = null!;
        vOut = null!;
        var fused = GetFusedQkv();
        if (fused is null || x.Shape[^1] != fused.InFeatures ||
            Wq is not InferenceLinearLayer wq || Wk is not InferenceLinearLayer wk || Wv is not InferenceLinearLayer wv)
            return false;

        int m = batch * seqLen;
        Tensor<float>? q = null, k = null, v = null;
        try
        {
            q = RentOutput(workspace, batch, seqLen, wq.OutFeatures);
            k = RentOutput(workspace, batch, seqLen, wk.OutFeatures);
            v = RentOutput(workspace, batch, seqLen, wv.OutFeatures);
            var tMatmul = DecodeProfiler.Begin();
            var tKernel = DecodeProfiler.Begin();
            fused.MatMul(x.DataPtr, q.DataPtr, k.DataPtr, v.DataPtr, m);
            DecodeProfiler.Mark(DecodeStage.Kernel, tKernel);
            wq.AddBiasIfPresent(q, m);
            wk.AddBiasIfPresent(k, m);
            wv.AddBiasIfPresent(v, m);
            DecodeProfiler.Mark(DecodeStage.Matmul, tMatmul);
        }
        catch
        {
            q?.Dispose();
            k?.Dispose();
            v?.Dispose();
            throw;
        }

        qOut = q;
        kOut = k;
        vOut = v;
        return true;
    }

    private static Tensor<float> RentOutput(Core.Memory.IWorkspace? workspace, int batch, int seqLen, int dim)
    {
        if (workspace is not null)
        {
            Span<int> dims = stackalloc int[3];
            dims[0] = batch;
            dims[1] = seqLen;
            dims[2] = dim;
            return workspace.Rent<float>(dims);
        }
        return new Tensor<float>(batch, seqLen, dim);
    }

    internal void PrebuildWide()
    {
        Wq.PrebuildWide();
        Wk.PrebuildWide();
        Wv.PrebuildWide();
        Wo.PrebuildWide();
        _ = GetFusedQkv();
    }

    public void FreeFloatWeights()
    {
        InvalidateFusedQkv();
        Wq.FreeFloatWeight();
        Wk.FreeFloatWeight();
        Wv.FreeFloatWeight();
        Wo.FreeFloatWeight();
    }

    /// <summary>Disables the Q8_0 wide repack on every projection (streaming reloads would
    /// rebuild it per token).</summary>
    internal void SuppressWide()
    {
        InvalidateFusedQkv();
        if (Wq is InferenceLinearLayer q) q.SuppressWide();
        if (Wk is InferenceLinearLayer k) k.SuppressWide();
        if (Wv is InferenceLinearLayer v) v.SuppressWide();
        if (Wo is InferenceLinearLayer o) o.SuppressWide();
    }

    public void Dispose() { Dispose(true); GC.SuppressFinalize(this); }
    protected virtual void Dispose(bool disposing)
    {
        if (_disposed) return;
        if (disposing)
        {
            InvalidateFusedQkv();
            // These are LinearLayers, they will only dispose if they own the weights.
            Wq.Dispose(); Wk.Dispose(); Wv.Dispose(); Wo.Dispose();
            _headGate?.Dispose();
            _qNorm?.Dispose(); _kNorm?.Dispose(); _vNorm?.Dispose();
            _kvANorm?.Dispose();
        }
        _disposed = true;
    }
    ~AttentionLayer() => Dispose(false);
    private void ThrowIfDisposed() => ObjectDisposedException.ThrowIf(_disposed, nameof(AttentionLayer));
}
