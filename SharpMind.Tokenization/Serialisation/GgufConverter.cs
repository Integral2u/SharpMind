using SharpMind.Tokenization.Bpe;
using SharpMind.Tokenization.PreTokeniser;
using SharpMind.Tokenization.Vocab;

namespace SharpMind.Tokenization.Serialisation;

/// <summary>
/// Converts GGUF-embedded tokenizer data to a SharpMind <see cref="BpeModel"/>.
///
/// GGUF stores all tokenizer data in its KV metadata:
///   tokenizer.ggml.tokens     — vocab strings in ID order
///   tokenizer.ggml.merges     — BPE merge rules as "left right" strings
///   tokenizer.ggml.scores     — per-token log-prob scores (informational)
///   tokenizer.ggml.token_type — per-token type flags:
///                                 1 = NORMAL
///                                 2 = UNKNOWN  → unk token
///                                 3 = CONTROL  → bos / eos / other specials
///                                 4 = USER_DEFINED
///                                 5 = UNUSED
///                                 6 = BYTE     → byte-level fallback tokens
///   tokenizer.ggml.bos_token_id — integer ID of the BOS token
///   tokenizer.ggml.eos_token_id — integer ID of the EOS token
///
/// Handles both GPT-2 byte-level BPE (Qwen, Llama-3/tiktoken, Phi) and
/// SentencePiece-based (LLaMA, LLaMA-2, Mistral, TinyLlama) models.
/// The correct encoding path is selected automatically based on whether
/// <c>tokenizer.ggml.merges</c> and <c>tokenizer.ggml.scores</c> are present.
/// </summary>
public static class GgufConverter
{
    // GGUF token_type values
    private const int TypeNormal      = 1;
    private const int TypeUnknown     = 2;
    private const int TypeControl     = 3;
    private const int TypeUserDefined = 4;
    private const int TypeUnused      = 5;
    private const int TypeByte        = 6;

    /// <summary>
    /// Builds a <see cref="BpeModel"/> from raw GGUF vocab data.
    /// </summary>
    /// <param name="tokens">
    ///   Token strings in vocab-ID order (tokenizer.ggml.tokens).
    ///   This is passed directly to <see cref="Vocabulary"/> — no sorting required.
    /// </param>
    /// <param name="merges">
    ///   BPE merge rules as "left right" strings (tokenizer.ggml.merges).
    ///   Rank is their position in this array.
    /// </param>
    /// <param name="scores">
    ///   Token scores (tokenizer.ggml.scores). Used to rank candidate merges
    ///   when <paramref name="merges"/> is null/empty — SentencePiece-style
    ///   GGUFs (LLaMA/LLaMA-2, Mistral, TinyLlama) have no explicit merges
    ///   array, so <see cref="Bpe.BpeEncoder"/> falls back to score-ranked
    ///   greedy merging in that case.
    /// </param>
    /// <param name="tokenTypes">Per-token type flags (tokenizer.ggml.token_type). Used to find special tokens.</param>
    /// <param name="bosId">BOS token ID (tokenizer.ggml.bos_token_id).</param>
    /// <param name="eosId">EOS token ID (tokenizer.ggml.eos_token_id).</param>
    /// <param name="architecture">general.architecture; picks the pre-tokeniser when <paramref name="preTokenizer"/> does not.</param>
    /// <param name="preTokenizer">tokenizer.ggml.pre; picks the pre-tokeniser by llama.cpp's name table.</param>
    /// <param name="tokenizerModel">tokenizer.ggml.model: "gpt2" is byte-level BPE, "llama" SentencePiece; other or null leaves the encoder's own detection.</param>
    public static BpeModel Convert(
        string[]  tokens,
        string[]? merges,
        int[]?    tokenTypes,
        int       bosId,
        int       eosId,
        float[]?  scores = null,
        string?   architecture = null,
        string?   preTokenizer = null,
        string?   tokenizerModel = null)
    {
        ArgumentNullException.ThrowIfNull(tokens);
        if (tokens.Length == 0)
            throw new ArgumentException("Token list is empty — GGUF vocab data is missing.", nameof(tokens));
        
        // Resolve byte mapping
        // GGUF explicitly marks byte tokens with type=6.
        // We build a map: byte [0..255] -> token string.
        var byteMap = new string[256];
        for (int i = 0; i < 256; i++) byteMap[i] = $"<0x{i:X2}>";

        if (tokenTypes != null)
        {
            int limit = Math.Min(tokens.Length, tokenTypes.Length);
            for (int i = 0; i < limit; i++)
            {
                if (tokenTypes[i] == TypeByte)
                {
                    // Try to determine which byte this represents.
                    // Usually, byte tokens appear in order 0..255.
                    // A safer way is to check if the token string is a known byte representation.
                    // For now, we'll use the index-based heuristic if we find exactly 256 TypeByte tokens.
                }
            }
        }
        // Tokens are passed through as-is; the BPE encoder handles byte-level
        // fallback during encode. No byte-map preprocessing is needed.
        
        // Resolve special token strings
        // ... (rest of the method)


        // BOS / EOS: use the explicit IDs from GGUF metadata.
        string bosToken = IdToToken(tokens, bosId) ?? SpecialTokens.DefaultBos;
        string eosToken = IdToToken(tokens, eosId) ?? SpecialTokens.DefaultEos;

        // UNK: first token whose type flag is UNKNOWN (2).
        // Fallback to scanning common names, then the SharpMind default.
        string unkToken = FirstOfType(tokens, tokenTypes, TypeUnknown)
                       ?? FirstNamed(tokens, "<unk>", "[UNK]", "<|unk|>", "<|unknown|>")
                       ?? SpecialTokens.DefaultUnk;

        // PAD: GGUF has no dedicated pad-type flag; scan common names.
        // Most models tie pad to EOS or don't define one — fall back to EOS.
        string padToken = FirstNamed(tokens, "<pad>", "[PAD]", "<|pad|>", "<|padding|>")
                       ?? eosToken;

        // Additional control tokens: type=3 that are not already bos/eos/unk/pad.
        // These are things like <|im_start|>, <|system|>, <|reserved_n|>, etc.
        var additional = new List<string>();
        if (tokenTypes != null)
        {
            int limit = Math.Min(tokens.Length, tokenTypes.Length);
            for (int i = 0; i < limit; i++)
            {
                if (tokenTypes[i] != TypeControl) continue;
                string tok = tokens[i];
                if (tok != bosToken && tok != eosToken && tok != unkToken && tok != padToken)
                    additional.Add(tok);
            }
        }

        var specials = new SpecialTokens(unkToken, bosToken, eosToken, padToken, additional);

        // Vocabulary
        // GGUF tokens are already in ID order — pass the list directly to the
        // internal Vocabulary constructor that preserves the existing ordering.
        var vocab = new Vocabulary(tokens, specials);

        // Merge rules
        // Each entry is "left right" — same format as HuggingFace tokenizer.json.
        var mergeList = new List<MergeRule>();
        if (merges != null)
        {
            for (int rank = 0; rank < merges.Length; rank++)
            {
                string[] parts = merges[rank].Split(' ', 2, StringSplitOptions.None);
                if (parts.Length == 2)
                    mergeList.Add(new MergeRule(parts[0], parts[1], parts[0] + parts[1], rank));
            }
        }        

        // PreTokeniser: chosen as llama.cpp does, see SelectPreTokeniser.
        // Original LLaMA/LLaMA-2/Mistral/TinyLlama GGUFs are SentencePiece-
        // based: they have no merges array at all, and instead rank merges by
        // tokenizer.ggml.scores. mergeList will be empty in that case, and
        // BpeEncoder detects it (via the scores array below) and switches to
        // score-ranked SentencePiece-style merging instead of silently
        // tokenising everything byte-by-byte.
        IPreTokeniser preTokeniser = SelectPreTokeniser(preTokenizer, architecture, merges);
        return new BpeModel(vocab, mergeList, preTokeniser, scores, sentencePiece: SentencePieceFromModel(tokenizerModel))
        {
            GgufPreTokenizer = preTokenizer,
            GgufTokenizerModel = tokenizerModel,
        };
    }

    /// <summary>
    /// What <c>tokenizer.ggml.model</c> says about the encoding: "llama" is SentencePiece, "gpt2" byte-level
    /// BPE; the other llama.cpp values (bert, t5, rwkv, ...) and null decide nothing.
    /// </summary>
    internal static bool? SentencePieceFromModel(string? tokenizerModel) => tokenizerModel?.ToLowerInvariant() switch
    {
        "gpt2" => false,
        "llama" => true,
        _ => null,
    };

    /// <summary>
    /// Selects the pre-tokeniser the way llama.cpp does: by <c>tokenizer.ggml.pre</c> when it names a
    /// known type, otherwise by <c>general.architecture</c>. SentencePiece vocabularies never call the
    /// pre-tokeniser, so their routing here does not matter.
    /// </summary>
    private static IPreTokeniser SelectPreTokeniser(string? preTokenizer, string? architecture, string[]? merges = null)
    {
        if (FromGgufPre(preTokenizer) is { } known)
            return known;

        if (string.IsNullOrWhiteSpace(architecture))
            return new Gpt2PreTokeniser();

        string arch = architecture.ToLowerInvariant();

        // Llama 1/2 uses SentencePiece (no merges array); Llama 3+ uses tiktoken (has merges)
        bool hasMerges = merges is { Length: > 0 };

        if (arch.StartsWith("qwen35") || arch == "sensenova_loop")
            return new Cl100kPreTokeniser(Cl100kVariant.Qwen35);
        if (arch.StartsWith("zonos3"))
            return new SuperBpePreTokeniser();
        // Mistral 3 / Ministral use "tekken" (no llama.cpp-verified port here yet); its single-digit
        // rule makes Qwen2 the closest of the patterns we have.
        if (arch.Contains("qwen") || arch is "mistral3" or "ministral")
            return new Cl100kPreTokeniser(Cl100kVariant.Qwen2);
        // LFM2/2.5/3 declare tokenizer.ggml.pre = lfm2; keep the architecture fallback for GGUFs
        // that omit it. SentencePiece vocabularies never call the pre-tokeniser, so LFM1 is harmless here.
        if ((arch.StartsWith("llama") && hasMerges) || arch.StartsWith("lfm"))
            return new Cl100kPreTokeniser(Cl100kVariant.Llama3);
        if (arch.Contains("deepseek")
            || arch.StartsWith("phi3") || arch.StartsWith("phi4")
            || arch.StartsWith("gemma2") || arch.StartsWith("gemma3") || arch.StartsWith("gemma-3")
            || arch is "dbrx")
            return new Cl100kPreTokeniser(Cl100kVariant.Cl100k);

        return new Gpt2PreTokeniser();
    }

    /// <summary>
    /// Maps a GGUF <c>tokenizer.ggml.pre</c> name to its pre-tokeniser, using llama.cpp's name table
    /// (<c>llama-vocab.cpp</c>, b8683) for the types SharpMind implements. Null for unknown/absent names.
    /// </summary>
    public static IPreTokeniser? FromGgufPre(string? pre) => pre?.ToLowerInvariant() switch
    {
        "qwen2" or "deepseek-r1-qwen" or "kormo" or "f2llmv2" or "stablelm2" or "hunyuan" or "solar-open"
            => new Cl100kPreTokeniser(Cl100kVariant.Qwen2),
        "qwen35" or "sensenova_loop" => new Cl100kPreTokeniser(Cl100kVariant.Qwen35),
        "zonos3" => new SuperBpePreTokeniser(),
        "llama3" or "llama-v3" or "llama-bpe" or "falcon3" or "falcon-h1" or "pixtral" or "midm-2.0"
            or "lfm2" or "jina-v5-nano"
            => new Cl100kPreTokeniser(Cl100kVariant.Llama3),
        "dbrx" or "smaug-bpe" or "glm4" or "chatglm-bpe" => new Cl100kPreTokeniser(Cl100kVariant.Cl100k),
        "deepseek-llm" => SequentialRegexPreTokeniser.DeepSeekLlm,
        "deepseek-coder" => SequentialRegexPreTokeniser.DeepSeekCoder,
        "deepseek-v3" or "hunyuan-dense" or "joyai-llm" => SequentialRegexPreTokeniser.DeepSeek3,
        "gpt-2" or "phi-2" or "jina-es" or "jina-de" or "gigachat" or "jina-v2-es" or "jina-v2-de"
            or "a.x-4.0" or "mellum" or "modern-bert" or "jina-v1-en" or "jina-v2-code" or "roberta-bpe"
            or "mpt" or "olmo"
            => new Gpt2PreTokeniser(),
        _ => null,
    };

    // Helpers

    private static string? IdToToken(string[] tokens, int id)
        => id >= 0 && id < tokens.Length ? tokens[id] : null;

    private static string? FirstOfType(string[] tokens, int[]? types, int targetType)
    {
        if (types == null) return null;
        int limit = Math.Min(tokens.Length, types.Length);
        for (int i = 0; i < limit; i++)
            if (types[i] == targetType) return tokens[i];
        return null;
    }

    private static string? FirstNamed(string[] tokens, params string[] candidates)
    {
        var set = new HashSet<string>(tokens, StringComparer.Ordinal);
        foreach (string c in candidates)
            if (set.Contains(c)) return c;
        return null;
    }
}
