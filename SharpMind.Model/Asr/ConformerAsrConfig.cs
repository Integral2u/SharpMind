using SharpMind.Model.Format;

namespace SharpMind.Model.Asr;

/// <summary>Transducer head used by a NeMo-style conformer ASR checkpoint.</summary>
public enum AsrHeadType
{
    /// <summary>Plain RNN-T: the joint predicts a token or blank.</summary>
    Rnnt,

    /// <summary>Token-and-duration: the joint adds duration-bin logits.</summary>
    Tdt,

    /// <summary>CTC-only: the encoder feeds a linear CTC head, with no predictor or joint.</summary>
    Ctc,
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

/// <summary>Decoder head a host can pick on a checkpoint that carries several.</summary>
public enum AsrDecodeMode
{
    /// <summary>The checkpoint's primary head (TDT/RNNT).</summary>
    Default,

    /// <summary>The auxiliary CTC head, where present.</summary>
    Ctc,
}

/// <summary>Tensor naming convention of a NeMo conformer ASR GGUF.</summary>
internal enum AsrTensorLayout
{
    /// <summary>NVIDIA <c>asr</c> GGUFs (<c>encoder.layers.*.self_attn.linear_q</c>).</summary>
    Nvidia,

    /// <summary>handy-computer/transcribe.cpp GGUFs (<c>enc.blocks.*</c>, <c>attn.linear_q</c>).</summary>
    ParakeetHandy,

    /// <summary>CrispASR/cstr GGUFs (<c>encoder.layers.*</c>, <c>attn.q</c>).</summary>
    ParakeetCstr,
}

/// <summary>
/// Metadata and vocabulary for a NeMo conformer ASR GGUF. Two conventions are
/// supported: NVIDIA's <c>asr.*</c> files (Nemotron RNNT, Parakeet TDT v3) and
/// the transcribe.cpp/CrispASR <c>parakeet.*</c> files (Parakeet TDT-CTC/RRNT),
/// with the tensor-name differences handled by <see cref="AsrTensorNames"/>.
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
    public bool HasCtc { get; private init; }
    public int[] Durations { get; private init; } = [];
    public required string[] Vocab { get; init; }
    public required IReadOnlyDictionary<string, int> PromptIds { get; init; }
    internal AsrTensorLayout Layout { get; private init; }

    /// <summary>True when the checkpoint carries a language-prompt MLP.</summary>
    public bool HasPrompt => NumPrompts > 0;

    /// <summary>True when the joint emits duration logits after the token logits.</summary>
    public bool IsTdt => HeadType == AsrHeadType.Tdt;

    /// <summary>Joint output width (token logits plus duration bins for TDT).</summary>
    public int JointOutputs => VocabSize + (IsTdt ? Durations.Length : 0);

    /// <summary>The pre-encode uses causal padding only for streaming checkpoints.</summary>
    public bool CausalPreEncode => ContextStyle == AsrContextStyle.ChunkedLimited;

    internal AsrTensorNames Names => AsrTensorNames.For(Layout);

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

    public bool IsAsrGguf(ModelMetaData meta)
    {
        string arch = meta.GetString("general.architecture");
        return arch.Equals("asr", StringComparison.OrdinalIgnoreCase) ||
               arch.Equals("parakeet", StringComparison.OrdinalIgnoreCase);
    }

    public static ConformerAsrConfig Load(ModelMetaData meta)
    {
        ArgumentNullException.ThrowIfNull(meta);
        string arch = meta.GetString("general.architecture");
        if (arch.Equals("parakeet", StringComparison.OrdinalIgnoreCase) ||
            Has(meta, "stt.parakeet.encoder.d_model") || Has(meta, "parakeet.d_model"))
            return LoadParakeet(meta);
        return LoadAsr(meta);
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

    private static ConformerAsrConfig LoadParakeet(ModelMetaData meta)
    {
        string[] vocab = GetStringArray(meta, "tokenizer.ggml.tokens");
        int blank = (int)LongAny(meta, Math.Max(0, vocab.Length - 1),
            "tokenizer.ggml.blank_token_id", "parakeet.blank_id");
        int[] durations = IntsAny(meta,
            "stt.parakeet.tdt.durations", "parakeet.tdt_durations");
        if (durations.Length == 0)
        {
            int bins = (int)LongAny(meta, 0, "parakeet.n_tdt_durations");
            if (bins > 0) durations = [.. Enumerable.Range(0, bins)];
        }

        int vocabSize = (int)LongAny(meta, blank + 1,
            "stt.parakeet.predictor.vocab", "parakeet.vocab_size");
        // CrispASR stores the piece count; the predictor table also has blank.
        if (vocabSize <= blank) vocabSize = blank + 1;

        return new ConformerAsrConfig
        {
            Layout = DetectLayout(meta),
            DModel = (int)LongAny(meta, 512,
                "stt.parakeet.encoder.d_model", "parakeet.encoder.d_model", "parakeet.d_model"),
            NumLayers = (int)LongAny(meta, 17,
                "stt.parakeet.encoder.n_layers", "parakeet.encoder.n_layers", "parakeet.n_layers"),
            NumHeads = (int)LongAny(meta, 8,
                "stt.parakeet.encoder.n_heads", "parakeet.encoder.n_heads", "parakeet.n_heads"),
            FfnDim = (int)LongAny(meta, 2048,
                "stt.parakeet.encoder.d_ff", "parakeet.encoder.d_ff", "parakeet.ff_dim"),
            ConvKernel = (int)LongAny(meta, 9,
                "stt.parakeet.encoder.conv_kernel", "parakeet.encoder.conv_kernel", "parakeet.conv_kernel"),
            SubsamplingFactor = (int)LongAny(meta, 8,
                "stt.parakeet.encoder.subsampling_factor", "parakeet.encoder.subsampling_factor",
                "parakeet.subsampling_factor"),
            SubsamplingChannels = (int)LongAny(meta, 256,
                "stt.parakeet.encoder.subsampling_channels", "parakeet.encoder.subsampling_channels",
                "parakeet.subsampling_channels"),
            FeatIn = (int)LongAny(meta, 80,
                "stt.frontend.num_mels", "parakeet.n_mels", "parakeet.features"),
            PosEmbMaxLen = (int)LongAny(meta, 5000,
                "stt.parakeet.encoder.pos_emb_max_len", "parakeet.encoder.pos_emb_max_len",
                "parakeet.pos_emb_max_len"),
            LeftContext = -1,
            RightContext = -1,
            NumMels = (int)LongAny(meta, 80,
                "stt.frontend.num_mels", "parakeet.n_mels", "parakeet.features"),
            NFft = (int)LongAny(meta, 512, "stt.frontend.n_fft", "parakeet.n_fft"),
            WinLength = (int)LongAny(meta, 400, "stt.frontend.win_length", "parakeet.win_length"),
            HopLength = (int)LongAny(meta, 160, "stt.frontend.hop_length", "parakeet.hop_length"),
            SampleRate = (int)LongAny(meta, 16000, "stt.frontend.sample_rate", "parakeet.sample_rate"),
            Preemphasis = FloatAny(meta, 0.97f, "stt.frontend.pre_emphasis", "parakeet.preemph"),
            NumPrompts = 0,
            VocabSize = vocabSize,
            BlankId = blank,
            PredEmbedDim = (int)LongAny(meta, 640,
                "stt.parakeet.predictor.hidden", "parakeet.pred_hidden"),
            PredHidden = (int)LongAny(meta, 640,
                "stt.parakeet.predictor.hidden", "parakeet.pred_hidden"),
            PredLayers = (int)LongAny(meta, 1,
                "stt.parakeet.predictor.n_layers", "parakeet.pred_layers"),
            JointDim = (int)LongAny(meta, 640,
                "stt.parakeet.joint.hidden", "parakeet.joint_hidden"),
            MaxSymbolsPerStep = (int)LongAny(meta, 10,
                "stt.parakeet.tdt.max_symbols", "parakeet.max_symbols"),
            AutoPromptId = -1,
            HeadType = ParseHead(StringAny(meta,
                durations.Length > 0 ? "tdt" : "rnnt",
                "stt.parakeet.head_kind", "parakeet.head_kind")),
            ContextStyle = AsrContextStyle.Regular,
            ConvNorm = string.Equals(
                StringAny(meta, "batch_norm", "stt.parakeet.encoder.conv_norm_type", "parakeet.conv_norm"),
                "layer_norm", StringComparison.OrdinalIgnoreCase)
                ? AsrConvNormType.LayerNorm
                : AsrConvNormType.BatchNorm,
            MelNormalization = string.Equals(
                StringAny(meta, "per_feature", "stt.frontend.normalize", "parakeet.normalize"),
                "per_feature", StringComparison.OrdinalIgnoreCase)
                ? AsrMelNormalization.PerFeature
                : AsrMelNormalization.None,
            CausalBlockConv = false,
            CacheSupported = false,
            HasCtc = meta.Tensors.Any(t => t.Name is "ctc.weight" or "head.ctc.weight"),
            Durations = durations,
            Vocab = vocab,
            PromptIds = new Dictionary<string, int>(),
        };
    }

    private static ConformerAsrConfig LoadAsr(ModelMetaData meta)
    {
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
            Layout = DetectLayout(meta),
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
            HasCtc = meta.Tensors.Any(t => t.Name is "ctc.weight" or "head.ctc.weight"),
            Durations = durations,
            Vocab = vocab,
            PromptIds = prompts,
        };
    }

    internal static AsrTensorLayout DetectLayout(ModelMetaData meta)
    {
        if (meta.Tensors.Any(t => t.Name == "encoder.pre_encode.out.weight"))
            return AsrTensorLayout.Nvidia;
        if (meta.Tensors.Any(t => t.Name == "enc.pre_encode.out.weight"))
            return AsrTensorLayout.ParakeetHandy;
        if (meta.Tensors.Any(t => t.Name == "encoder.pre.out.weight"))
            return AsrTensorLayout.ParakeetCstr;
        return AsrTensorLayout.Nvidia;
    }

    private static AsrHeadType ParseHead(string value) =>
        value.Equals("tdt", StringComparison.OrdinalIgnoreCase) ? AsrHeadType.Tdt
        : value.Equals("ctc", StringComparison.OrdinalIgnoreCase) ? AsrHeadType.Ctc
        : AsrHeadType.Rnnt;

    private static AsrContextStyle ParseContextStyle(string value) =>
        value.Equals("regular", StringComparison.OrdinalIgnoreCase)
            ? AsrContextStyle.Regular
            : AsrContextStyle.ChunkedLimited;

    private static bool Has(ModelMetaData meta, string key) =>
        meta.KvPairs.Any(pair => pair.Key == key);

    private static long LongAny(ModelMetaData meta, long fallback, params string[] keys)
    {
        foreach (string key in keys)
            if (Has(meta, key)) return meta.GetLong(key, fallback);
        return fallback;
    }

    private static float FloatAny(ModelMetaData meta, float fallback, params string[] keys)
    {
        foreach (string key in keys)
            if (Has(meta, key)) return meta.GetFloat(key, fallback);
        return fallback;
    }

    private static string StringAny(ModelMetaData meta, string fallback, params string[] keys)
    {
        foreach (string key in keys)
            if (Has(meta, key)) return meta.GetString(key, fallback);
        return fallback;
    }

    private static int[] IntsAny(ModelMetaData meta, params string[] keys)
    {
        foreach (string key in keys)
        {
            KvPair? pair = meta.KvPairs.FirstOrDefault(p => p.Key == key);
            if (pair?.Value is int[] values) return values;
        }
        return [];
    }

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
