using SharpMind.Model.Format;

namespace SharpMind.Model.Asr;

/// <summary>Transducer head used by a NeMo-style conformer ASR checkpoint.</summary>
public enum AsrHeadType
{
    /// <summary>Plain RNN-T: the joint predicts a token or blank.</summary>
    Rnnt,

    /// <summary>Token-and-duration: the joint adds duration-bin logits.</summary>
    Tdt,
}

/// <summary>Attention pattern of the conformer encoder.</summary>
public enum AsrContextStyle
{
    /// <summary>Cache-aware streaming layout (left/right chunk limits).</summary>
    ChunkedLimited,

    /// <summary>Full (offline) self-attention over the utterance.</summary>
    Regular,
}

/// <summary>Normalisation inside the conformer convolution module.</summary>
public enum AsrConvNormType
{
    LayerNorm,
    BatchNorm,
}

/// <summary>How the mel frontend normalises log-mel features.</summary>
public enum AsrMelNormalization
{
    None,
    PerFeature,
}

/// <summary>
/// Metadata and vocabulary for a NeMo-style <c>asr</c> GGUF (Nemotron RNNT,
/// Parakeet TDT, ...). Every value comes from the file's <c>asr.*</c> keys, so
/// the same runtime covers offline full-attention and cache-aware streaming
/// checkpoints without per-family branches in the host.
/// </summary>
public sealed class ConformerAsrConfig
{
    public int DModel { get; private init; }
    public int NumLayers { get; private init; }
    public int NumHeads { get; private init; }
    public int FfnDim { get; private init; }
    public int ConvKernel { get; private init; }
    public int SubsamplingFactor { get; private init; }
    public int SubsamplingChannels { get; private init; }
    public int FeatIn { get; private init; }
    public int PosEmbMaxLen { get; private init; }
    public int LeftContext { get; private init; }
    public int RightContext { get; private init; }
    public int NumMels { get; private init; }
    public int NFft { get; private init; }
    public int HopLength { get; private init; }
    public int WinLength { get; private init; }
    public int SampleRate { get; private init; }
    public float Preemphasis { get; private init; }
    public int NumPrompts { get; private init; }
    public int VocabSize { get; private init; }
    public int BlankId { get; private init; }
    public int PredEmbedDim { get; private init; }
    public int PredHidden { get; private init; }
    public int PredLayers { get; private init; }
    public int JointDim { get; private init; }
    public int MaxSymbolsPerStep { get; private init; }
    public int AutoPromptId { get; private init; }
    public AsrHeadType HeadType { get; private init; }
    public AsrContextStyle ContextStyle { get; private init; }
    public AsrConvNormType ConvNorm { get; private init; }
    public AsrMelNormalization MelNormalization { get; private init; }
    public bool CausalBlockConv { get; private init; }
    public bool CacheSupported { get; private init; }
    public int[] Durations { get; private init; } = [];
    public required string[] Vocab { get; init; }
    public required IReadOnlyDictionary<string, int> PromptIds { get; init; }

    /// <summary>True when the checkpoint carries a language-prompt MLP.</summary>
    public bool HasPrompt => NumPrompts > 0;

    /// <summary>True when the joint emits duration logits after the token logits.</summary>
    public bool IsTdt => HeadType == AsrHeadType.Tdt;

    /// <summary>Joint output width (token logits plus duration bins for TDT).</summary>
    public int JointOutputs => VocabSize + (IsTdt ? Durations.Length : 0);

    /// <summary>The pre-encode uses causal padding only for streaming checkpoints.</summary>
    public bool CausalPreEncode => ContextStyle == AsrContextStyle.ChunkedLimited;

    /// <summary>Frontend geometry for <see cref="AsrMel"/>.</summary>
    public AsrMelOptions MelOptions => new()
    {
        NumMels = NumMels,
        NFft = NFft,
        HopLength = HopLength,
        WinLength = WinLength,
        Preemphasis = Preemphasis,
        NormalizePerFeature = MelNormalization == AsrMelNormalization.PerFeature,
    };

    public bool IsAsrGguf(ModelMetaData meta) =>
        string.Equals(meta.GetString("general.architecture"), "asr", StringComparison.OrdinalIgnoreCase);

    public static ConformerAsrConfig Load(ModelMetaData meta)
    {
        ArgumentNullException.ThrowIfNull(meta);

        string[] vocab = GetStringArray(meta, "asr.tokenizer.vocab");
        string[] promptEntries = GetStringArray(meta, "asr.rnnt.prompt_dictionary");
        int numPrompts = (int)meta.GetLong("asr.rnnt.num_prompts", 0);
        var prompts = new Dictionary<string, int>(StringComparer.OrdinalIgnoreCase);
        int autoId = -1;
        int firstId = -1;
        foreach (string entry in promptEntries)
        {
            int colon = entry.LastIndexOf(':');
            if (colon <= 0 || !int.TryParse(entry[(colon + 1)..], out int id)) continue;
            string key = entry[..colon];
            prompts[key] = id;
            if (firstId < 0) firstId = id;
            if (string.Equals(key, "auto", StringComparison.OrdinalIgnoreCase)) autoId = id;
        }
        if (numPrompts > 0 && prompts.Count == 0)
            throw new InvalidDataException(
                $"asr.rnnt.num_prompts is {numPrompts} but asr.rnnt.prompt_dictionary is empty.");
        // NeMo maps the empty hint to its "auto" slot, falling back to the first
        // dictionary entry when the checkpoint has no explicit auto entry.
        if (autoId < 0) autoId = firstId;

        AsrContextStyle style = ParseContextStyle(meta.GetString("asr.encoder.att_context_style", "chunked_limited"));
        AsrHeadType head = ParseHead(meta.GetString("asr.head_type", "rnnt"));
        int[] durations = GetIntArray(meta, "asr.tdt.durations");
        if (head == AsrHeadType.Tdt && durations.Length == 0)
            throw new InvalidDataException("asr.head_type is tdt but asr.tdt.durations is missing.");

        bool causalConv = string.Equals(
            meta.GetString("asr.encoder.conv_context", "none"), "causal", StringComparison.OrdinalIgnoreCase);

        int left = (int)meta.GetLong("asr.encoder.offline_left_ctx",
            (int)meta.GetLong("asr.encoder.train_left_ctx", style == AsrContextStyle.ChunkedLimited ? 56 : -1));
        int right = (int)meta.GetLong("asr.encoder.offline_right_ctx",
            (int)meta.GetLong("asr.encoder.train_right_ctx", style == AsrContextStyle.ChunkedLimited ? 3 : -1));

        return new ConformerAsrConfig
        {
            DModel = (int)meta.GetLong("asr.encoder.d_model", 1024),
            NumLayers = (int)meta.GetLong("asr.encoder.n_layers", 24),
            NumHeads = (int)meta.GetLong("asr.encoder.n_heads", 8),
            FfnDim = (int)meta.GetLong("asr.encoder.d_ff", 4096),
            ConvKernel = (int)meta.GetLong("asr.encoder.conv_kernel_size", 9),
            SubsamplingFactor = (int)meta.GetLong("asr.encoder.subsampling_factor", 8),
            SubsamplingChannels = (int)meta.GetLong("asr.encoder.subsampling_conv_channels", 256),
            FeatIn = (int)meta.GetLong("asr.encoder.feat_in", 128),
            PosEmbMaxLen = (int)meta.GetLong("asr.encoder.pos_emb_max_len", 5000),
            LeftContext = style == AsrContextStyle.ChunkedLimited ? Math.Max(0, left) : -1,
            RightContext = style == AsrContextStyle.ChunkedLimited ? Math.Max(0, right) : -1,
            NumMels = (int)meta.GetLong("asr.preprocessor.features", 128),
            NFft = (int)meta.GetLong("asr.preprocessor.n_fft", 512),
            WinLength = (int)MathF.Round(meta.GetFloat("asr.preprocessor.window_size", 0.025f) * 16000f),
            HopLength = (int)MathF.Round(meta.GetFloat("asr.preprocessor.window_stride", 0.01f) * 16000f),
            SampleRate = (int)meta.GetLong("asr.preprocessor.sample_rate", 16000),
            Preemphasis = meta.GetFloat("asr.preprocessor.preemph", 0.97f),
            NumPrompts = numPrompts,
            VocabSize = (int)meta.GetLong("asr.rnnt.vocab_size", 13088),
            BlankId = (int)meta.GetLong("asr.rnnt.blank_id", 13087),
            PredEmbedDim = (int)meta.GetLong("asr.rnnt.pred_embed_dim", 640),
            PredHidden = (int)meta.GetLong("asr.rnnt.pred_hidden", 640),
            PredLayers = (int)meta.GetLong("asr.rnnt.pred_num_layers", 2),
            JointDim = (int)meta.GetLong("asr.rnnt.joint_dim", 640),
            MaxSymbolsPerStep = (int)meta.GetLong("asr.rnnt.max_symbols_per_step", 10),
            AutoPromptId = autoId,
            HeadType = head,
            ContextStyle = style,
            ConvNorm = string.Equals(meta.GetString("asr.encoder.conv_norm", "layer_norm"),
                "batch_norm", StringComparison.OrdinalIgnoreCase)
                ? AsrConvNormType.BatchNorm
                : AsrConvNormType.LayerNorm,
            MelNormalization = string.Equals(meta.GetString("asr.preprocessor.normalize", "NA"),
                "per_feature", StringComparison.OrdinalIgnoreCase)
                ? AsrMelNormalization.PerFeature
                : AsrMelNormalization.None,
            CausalBlockConv = causalConv,
            CacheSupported = meta.GetLong("asr.encoder.cache_supported",
                style == AsrContextStyle.ChunkedLimited ? 1 : 0) != 0,
            Durations = durations,
            Vocab = vocab,
            PromptIds = prompts,
        };
    }

    public int ResolvePrompt(string? language)
    {
        if (!HasPrompt) return -1;

        if (string.IsNullOrWhiteSpace(language) ||
            string.Equals(language, "auto", StringComparison.OrdinalIgnoreCase))
            return AutoPromptId;

        if (PromptIds.TryGetValue(language, out int id)) return id;
        if (string.Equals(language, "English", StringComparison.OrdinalIgnoreCase) &&
            PromptIds.TryGetValue("en-US", out id)) return id;

        throw new NotSupportedException(
            $"This ASR model does not support language '{language}'. Use a locale such as en-US, de-DE or auto.");
    }

    private static AsrHeadType ParseHead(string value) =>
        value.Equals("tdt", StringComparison.OrdinalIgnoreCase) ? AsrHeadType.Tdt : AsrHeadType.Rnnt;

    private static AsrContextStyle ParseContextStyle(string value) =>
        value.Equals("regular", StringComparison.OrdinalIgnoreCase)
            ? AsrContextStyle.Regular
            : AsrContextStyle.ChunkedLimited;

    private static string[] GetStringArray(ModelMetaData meta, string key)
    {
        KvPair? kv = meta.KvPairs.FirstOrDefault(p => p.Key == key);
        return kv?.Value as string[] ?? [];
    }

    private static int[] GetIntArray(ModelMetaData meta, string key)
    {
        KvPair? kv = meta.KvPairs.FirstOrDefault(p => p.Key == key);
        return kv?.Value as int[] ?? [];
    }
}
