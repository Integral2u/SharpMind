namespace SharpMind.Core;

public sealed record SharpMindConfig
{
    // JigSaw Pointers (Abstract method names)
    public const string PtrPointWise = "ApplyPointwise";
    public const string PtrGate = "ApplyGate";
    public const string PtrRMSNorm = "ApplyRMSNormRow";
    public const string PtrSoftmax = "ApplySoftmaxRow";

    public const string PtrAttention = "ScaledDotProduct";
    public const string PtrFfn = "ApplyFfn";
    public const string PtrNorm = "ApplyRow";
    public const string PtrArch = "Forward";

    //  Activation Keys
    public const string KeyPointWise = "pointwise";
    public const string KeyGate = "gate";
    public const string KeyRMSNorm = "rmsnorm";
    public const string KeySoftmax = "softmax";

    // Model Layer Keys
    public const string KeyAttention = "attention";
    public const string KeyAttentionQ8 = "attention_q8";
    public const string KeyAttentionQ4 = "attention_q4";
    public const string KeyAttentionI8 = "attention_i8";
    public const string KeyAttentionF16 = "attention_f16";
    public const string KeyFfn = "ffn";
    public const string KeyNorm = "norm";
    public const string KeyArch = "arch";
    // Training Keys
    public const string KeyAdamW = "adamw";
    public const string KeyGradNorm = "gradnorm";
    // Gradient Backward Keys
    public const string KeyGradLinear = "gradlinear";
    public const string KeyGradRMSNorm = "gradrmsnorm";
    public const string KeyGradLayerNorm = "gradlayernorm";
    public const string KeyGradAttention = "gradattention";
    public const string KeyGradEmbedding = "gradembedding";
    public const string KeyGradActivationSiLU = "gradactivationsilu";
    public const string KeyGradActivationGELU = "gradactivationgelu";
    // Norm Row Keys
    public const string KeyLayerNormRow = "layernormrow";

    // Activation Values
    public const string ValReLU = "relu";
    public const string ValReLUAvx2 = "reluavx2";
    public const string ValReLUFma = "relufma";
    public const string ValGELU = "gelu";
    public const string ValGELUAvx2 = "geluavx2";
    public const string ValGELUFma = "gelufma";
    public const string ValSiLU = "silu";
    public const string ValSiLUAvx2 = "siluavx2";
    public const string ValSiLUFma = "silufma";
    public const string ValSwiGLU = "swiglu";
    public const string ValSwiGLUAvx2 = "swigluavx2";
    public const string ValSwiGLUFma = "swiglufma";
    public const string ValGeGLU = "geglu";
    public const string ValGeGLUAvx2 = "gegluavx2";
    public const string ValGeGLUFma = "geglufma";
    public const string ValNone = "none";
    public const string ValNoneAvx2 = "noneavx2";
    public const string ValNoneFma = "nonefma";

    // Hardware Values
    public const string ValScalar = "scalar";
    public const string ValAvx2 = "avx2";
    public const string ValFma = "fma";

    // Attention Values
    public const string ValMhaAvx2 = "mhaavx2";
    public const string ValMhaFma = "mhafma";
    public const string ValMhaScalar = "mhascalar";
    public const string ValMhaFlashAvx2 = "mhaflashavx2";
    public const string ValMhaFlashFma = "mhaflashfma";
    public const string ValMhaFlashScalar = "mhaflashscalar";
    public const string ValGqaAvx2 = "gqaavx2";
    public const string ValGqaFma = "gqafma";
    public const string ValGqaScalar = "gqascalar";
    public const string ValGqaFlashAvx2 = "gqaflashavx2";
    public const string ValGqaFlashFma = "gqaflashfma";
    public const string ValGqaFlashScalar = "gqaflashscalar";
    public const string ValMqaAvx2 = "mqaavx2";
    public const string ValMqaFma = "mqafma";
    public const string ValMqaScalar = "mqascalar";
    public const string ValMqaFlashAvx2 = "mqaflashavx2";
    public const string ValMqaFlashFma = "mqaflashfma";
    public const string ValMqaFlashScalar = "mqaflashscalar";

    // Q8_0 Attention Values
    public const string ValMhaFlashQ8_0Avx2 = "mhaflashq8_0avx2";
    public const string ValMhaFlashQ8_0Fma = "mhaflashq8_0fma";
    public const string ValMhaFlashQ8_0Scalar = "mhaflashq8_0scalar";
    public const string ValGqaFlashQ8_0Avx2 = "gqaflashq8_0avx2";
    public const string ValGqaFlashQ8_0Fma = "gqaflashq8_0fma";
    public const string ValGqaFlashQ8_0Scalar = "gqaflashq8_0scalar";
    public const string ValMqaFlashQ8_0Avx2 = "mqaflashq8_0avx2";
    public const string ValMqaFlashQ8_0Fma = "mqaflashq8_0fma";
    public const string ValMqaFlashQ8_0Scalar = "mqaflashq8_0scalar";

    // Q4_0 Attention Values
    public const string ValMhaFlashQ4_0Avx2 = "mhaflashq4_0avx2";
    public const string ValMhaFlashQ4_0Fma = "mhaflashq4_0fma";
    public const string ValMhaFlashQ4_0Scalar = "mhaflashq4_0scalar";
    public const string ValGqaFlashQ4_0Avx2 = "gqaflashq4_0avx2";
    public const string ValGqaFlashQ4_0Fma = "gqaflashq4_0fma";
    public const string ValGqaFlashQ4_0Scalar = "gqaflashq4_0scalar";
    public const string ValMqaFlashQ4_0Avx2 = "mqaflashq4_0avx2";
    public const string ValMqaFlashQ4_0Fma = "mqaflashq4_0fma";
    public const string ValMqaFlashQ4_0Scalar = "mqaflashq4_0scalar";

    // F16 KV cache Attention Values
    public const string ValMhaFlashF16Avx2 = "mhaflashf16avx2";
    public const string ValMhaFlashF16Fma = "mhaflashf16fma";
    public const string ValMhaFlashF16Scalar = "mhaflashf16scalar";
    public const string ValGqaFlashF16Avx2 = "gqaflashf16avx2";
    public const string ValGqaFlashF16Fma = "gqaflashf16fma";
    public const string ValGqaFlashF16Scalar = "gqaflashf16scalar";
    public const string ValMqaFlashF16Avx2 = "mqaflashf16avx2";
    public const string ValMqaFlashF16Fma = "mqaflashf16fma";
    public const string ValMqaFlashF16Scalar = "mqaflashf16scalar";

    // int8 KV cache Attention Values
    public const string ValMhaFlashI8Avx2 = "mhaflashi8avx2";
    public const string ValMhaFlashI8Fma = "mhaflashi8fma";
    public const string ValMhaFlashI8Scalar = "mhaflashi8scalar";
    public const string ValGqaFlashI8Avx2 = "gqaflashi8avx2";
    public const string ValGqaFlashI8Fma = "gqaflashi8fma";
    public const string ValGqaFlashI8Scalar = "gqaflashi8scalar";
    public const string ValMqaFlashI8Avx2 = "mqaflashi8avx2";
    public const string ValMqaFlashI8Fma = "mqaflashi8fma";
    public const string ValMqaFlashI8Scalar = "mqaflashi8scalar";

    // Ffn Values
    public const string ValFfnDense = "dense";
    public const string ValFfnGated = "gated";
    public const string ValFfnMoE = "moe";

    // Norm Values
    public const string ValNormRMS = "rmsnorm";
    public const string ValNormRMSAvx2 = "rmsnormavx2";
    public const string ValNormRMSScalar = "rmsnormscalar";
    public const string ValNormLayer = "layernorm";
    public const string ValNormLayerAvx2 = "layernormavx2";
    public const string ValNormLayerScalar = "layernormscalar";

    // Linear Layer Keys
    public const string KeyLinear = "linear";
    public const string ValLinearAuto = "auto";
    public const string ValLinearFloat = "float";

    // Logit Layer Keys
    public const string KeyLogit = "logit";

    // Arch Values
    public const string ValDecoder = "decoder";
    public const string ValEncoder = "encoder";

    public ActivationKind Activation { get; init; } = ActivationKind.GELU;
    public GateKind Gate { get; init; } = GateKind.None;
    public FfnKind Ffn { get; init; } = FfnKind.Dense;
    public AttentionKind Attention { get; init; } = AttentionKind.MHA;
    public NormKind Norm { get; init; } = NormKind.RMSNorm;
    public ArchKind Arch { get; init; } = ArchKind.Decoder;
    public HardwareTier Hardware { get; init; } = HardwareTier.Auto;
    public bool Parallel { get; init; } = true;
    public bool FlashAttention { get; init; } = true;
    public bool UseHooks { get; init; } = false;

    public static SharpMindConfig Gpt => new()
    {
        Activation = ActivationKind.GELU,
        Gate = GateKind.None,
        Ffn = FfnKind.Dense,
        Attention = AttentionKind.MHA,
        Norm = NormKind.LayerNorm,
        Arch = ArchKind.Decoder,
    };

    public static SharpMindConfig Llama => new()
    {
        Activation = ActivationKind.SiLU,
        Gate = GateKind.SwiGLU,
        Ffn = FfnKind.Gated,
        Attention = AttentionKind.GQA,
        Norm = NormKind.RMSNorm,
        Arch = ArchKind.Decoder,
    };

    public static SharpMindConfig Bert => new()
    {
        Activation = ActivationKind.GELU,
        Gate = GateKind.None,
        Ffn = FfnKind.Dense,
        Attention = AttentionKind.MHA,
        Norm = NormKind.LayerNorm,
        Arch = ArchKind.Encoder,
    };
    public static SharpMindConfig Qwen => new()
    {
        Activation = ActivationKind.SiLU,
        Gate = GateKind.SwiGLU,
        Ffn = FfnKind.Gated,
        Attention = AttentionKind.MQA,
        Norm = NormKind.RMSNorm,
        Arch = ArchKind.Decoder,
    };

    public HardwareTier ResolvedHardware => Hardware switch
    {
        HardwareTier.Auto => HardwareTierHelpers.DetectBestTier(),
        _ => Hardware
    };


    /// <summary>
    /// Creates the correct <see cref="SharpMindConfig"/> for a model by reading
    /// model dimensions and an optional architecture name.
    /// The attention kind is always derived from NumHeads vs NumKvHeads.
    /// The <paramref name="architecture"/> string (e.g. "qwen2", "llama", "bert")
    /// selects the correct activation, gate, FFN, norm, and arch-type preset.
    /// </summary>
    public static SharpMindConfig ForModel(
        int numHeads, int numKvHeads,
        string? architecture = null,
        HardwareTier hw = HardwareTier.Auto)
    {
        var attn = numKvHeads switch
        {
            1 => AttentionKind.MQA,
            _ when numKvHeads == numHeads => AttentionKind.MHA,
            _ => AttentionKind.GQA
        };

        var (activation, gate, ffn, norm, arch) = architecture?.ToLowerInvariant() switch
        {
            "bert" => (ActivationKind.GELU, GateKind.None, FfnKind.Dense, NormKind.LayerNorm, ArchKind.Encoder),
            "roberta" or "albert" or "xlm-roberta" => (ActivationKind.GELU, GateKind.None, FfnKind.Dense, NormKind.LayerNorm, ArchKind.Encoder),
            "gpt2" or "gptj" or "falcon" or "starcoder" or "starcoder2"
                or "bloom" or "phi" or "phi2" => (ActivationKind.GELU, GateKind.None, FfnKind.Dense, NormKind.LayerNorm, ArchKind.Decoder),
            "opt" => (ActivationKind.ReLU, GateKind.None, FfnKind.Dense, NormKind.LayerNorm, ArchKind.Decoder),
            // FfnKind decides which layer ModelFactory builds (Dense/Gated/MoE), so
            // a routed-expert family listed with the dense or gated preset fails to
            // bind its tensors. gemma3n belongs with the Gemma line, not the
            // SiLU/SwiGLU fallback: like gemma2/3 it is a GeGLU model.
            "gemma" or "gemma2" or "gemma3" or "gemma-3" or "gemma3n" or "gemma4" or "gemma-4" => (ActivationKind.GELU, GateKind.GeGLU, FfnKind.Gated, NormKind.RMSNorm, ArchKind.Decoder),
            "mixtral" or "qwen2moe" or "qwen35moe" or "llama4" or "deepseek2" or "dbrx" => (ActivationKind.SiLU, GateKind.SwiGLU, FfnKind.MoE, NormKind.RMSNorm, ArchKind.Decoder),
            // Everything below is the same shape: SiLU + SwiGLU + RMSNorm decoder.
            // phi3 belongs here, not with the GELU/dense phi/phi2: Phi-3 is a gated
            // model whose ffn_up is the fused [HiddenDim, 2*FfnDim] gate+up matrix.
            // Listed as dense it built a "gate_proj" of [Hidden, FfnDim] and rejected
            // the file's twice-as-wide fused tensor as a size mismatch.
            "qwen2" or "qwen2vl" or "qwen3" or "qwen35" or "sensenova_loop" or "qwen3moe" or "qwq" or "phi3"
                or "mistral" or "mistral3" or "ministral" or "mixtral-instruct"
                or "llama" or "llama2" or "llama3" or "lfm2" or "lfm2moe" or "lfm3"
                or "gemma3e" or "olmo" or "olmo2" or "exaone" or "internlm2"
                or "glm4" or "deepseek" or "deepseek3" or "minicpm" or "cohere2"
                or "orion" or "jais" or "stablelm" or "plamo" or "granite"
                or "nemotron" or "smollm3" or "dots1" or "hunyuan-moe"
                => (ActivationKind.SiLU, GateKind.SwiGLU, FfnKind.Gated, NormKind.RMSNorm, ArchKind.Decoder),
            null or "" => (ActivationKind.SiLU, GateKind.SwiGLU, FfnKind.Gated, NormKind.RMSNorm, ArchKind.Decoder),
            _ when string.IsNullOrWhiteSpace(architecture) => (ActivationKind.SiLU, GateKind.SwiGLU, FfnKind.Gated, NormKind.RMSNorm, ArchKind.Decoder),
            // Unknown architectures fall back to the standard decoder preset rather
            // than throwing. GGUF gains new architecture strings constantly (and
            // vendors ship variants of their own), and essentially all of them are
            // SiLU/SwiGLU/RMSNorm decoders, so the fallback is correct in practice —
            // throwing here simply broke model families that worked before, which is
            // a far worse failure than an assumed preset. (The loud failure that
            // matters lives in the type bridge instead — GgufTypeMap rejects an
            // unimplemented quantization layout by name, because that silently yields
            // garbage weights, whereas an unrecognised architecture has a safe
            // default here. ModelFactory additionally rejects the architectures known
            // not to work, with the reason spelled out.)
            _ => (ActivationKind.SiLU, GateKind.SwiGLU, FfnKind.Gated, NormKind.RMSNorm, ArchKind.Decoder),
        };

        return new SharpMindConfig
        {
            Activation = activation,
            Gate = gate,
            Ffn = ffn,
            Attention = attn,
            Norm = norm,
            Arch = arch,
            Hardware = hw
        };
    }

    public Dictionary<string, string> ToJigSawMapping(Dictionary<string, string>? overrides = null, bool? parallel = null)
    {
        var config = parallel.HasValue ? this with { Parallel = parallel.Value } : this;
        var cfg = new MappingBuilder(ResolvedHardware)
            .ApplyPreset(config)
            .ApplyQuantPreset(config)
            .Build();
        if (overrides != null)
            foreach (var m in overrides) cfg[m.Key] = m.Value;
        return cfg;
    }
}
