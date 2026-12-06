using SharpMind.Model.Format;

namespace SharpMind.Model.Asr;

/// <summary>
/// Metadata and vocabulary for the cache-aware FastConformer-RNNT Nemotron ASR
/// GGUF. Values come from the file's <c>asr.*</c> keys; the offline encoder uses
/// the [56,13] attention context (the model's headline-accuracy setting).
/// </summary>
public sealed class NemotronAsrConfig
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
    public required string[] Vocab { get; init; }
    public required IReadOnlyDictionary<string, int> PromptIds { get; init; }

    /// <summary>Frontend geometry for <see cref="NemotronMel"/>.</summary>
    public NemotronMelOptions MelOptions => new()
    {
        NumMels = NumMels,
        NFft = NFft,
        HopLength = HopLength,
        WinLength = WinLength,
        Preemphasis = Preemphasis,
    };

    public bool IsAsrGguf(ModelMetaData meta) =>
        string.Equals(meta.GetString("general.architecture"), "asr", StringComparison.OrdinalIgnoreCase);

    public static NemotronAsrConfig Load(ModelMetaData meta)
    {
        ArgumentNullException.ThrowIfNull(meta);

        string[] vocab = GetStringArray(meta, "asr.tokenizer.vocab");
        string[] promptEntries = GetStringArray(meta, "asr.rnnt.prompt_dictionary");
        int numPrompts = (int)meta.GetLong("asr.rnnt.num_prompts", 128);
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

        return new NemotronAsrConfig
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
            LeftContext = (int)meta.GetLong("asr.encoder.offline_left_ctx",
                (int)meta.GetLong("asr.encoder.train_left_ctx", 56)),
            // The GGUF records the offline chunk as [56, 3]; the mask uses
            // chunk_size = right + 1 and left_chunks = left / chunk_size.
            RightContext = (int)meta.GetLong("asr.encoder.offline_right_ctx",
                (int)meta.GetLong("asr.encoder.train_right_ctx", 3)),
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
            Vocab = vocab,
            PromptIds = prompts,
        };
    }

    public int ResolvePrompt(string? language)
    {
        if (string.IsNullOrWhiteSpace(language) ||
            string.Equals(language, "auto", StringComparison.OrdinalIgnoreCase))
            return AutoPromptId;

        if (PromptIds.TryGetValue(language, out int id)) return id;
        // A few friendly names from the shared ASR surface.
        if (string.Equals(language, "English", StringComparison.OrdinalIgnoreCase) &&
            PromptIds.TryGetValue("en-US", out id)) return id;

        throw new NotSupportedException(
            $"Nemotron ASR does not support language '{language}'. Use a locale such as en-US, de-DE or auto.");
    }

    private static string[] GetStringArray(ModelMetaData meta, string key)
    {
        KvPair? kv = meta.KvPairs.FirstOrDefault(p => p.Key == key);
        return kv?.Value as string[] ?? [];
    }
}
