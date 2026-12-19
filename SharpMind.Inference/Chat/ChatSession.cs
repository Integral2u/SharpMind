using SharpMind.Inference.Agent;
using SharpMind.Inference.Chat.PromptFormatters;
using SharpMind.Inference.Grammar;
using SharpMind.Model;
using SharpMind.Model.Format;
using SharpMind.Tokenization;
using System.Collections.Concurrent;
using System.IO.Abstractions;
using System.Runtime.CompilerServices;
using System.Text.Json;
using System.Text.RegularExpressions;
using System.Text.Json.Nodes;
using System.Threading.Channels;

namespace SharpMind.Inference.Chat;

public sealed class ChatSession<T, K> : IChatSession where K : IKVCacheBuilder, new() where T : IGeneratorBuilder<K>, new()
{
    private readonly Tokenizer _tokenizer;
    private IGenerator<K> _generator = null!;
    /// <summary>
    /// Creates the session's generators when the host supplies them (batched
    /// serving). Null means the session builds <typeparamref name="T"/> itself,
    /// one private generator per session.
    /// </summary>
    private readonly Func<IGenerator<K>>? _generatorFactory;
    /// <summary>
    /// Optional hook that configures the builder (for example Medusa calibration
    /// or head-file options) before it creates a generator.
    /// </summary>
    private readonly IGeneratorBuilderConfigurator? _configureBuilder;
    private readonly Transformer _model;
    private readonly bool _disposeModel;
    private readonly List<ChatMessage> _history = [];
    private IChatPromptFormatter? _formatter;
    private readonly IChatPromptFormatter? _formatterOverride;
    private readonly IAgentBuilder? _agentBuilder;
    private readonly bool _addBos;
    private readonly bool _addEos;
    private bool _initialized;
    private bool _disposed;
    /// <summary>
    /// Test/observation hook: how many tokens were actually fed to the generator
    /// as prefill on the most recent turn (the full prompt on a fallback, the
    /// delta slice when the KV cache was extended incrementally).
    /// </summary>
    public int LastPrefillTokenCount { get; private set; }
    private IReadOnlyList<ChatMessage>? _filteredHistoryCache;
    private IReadOnlyList<ChatMessage>? _promptHistoryCache;
    // IO interceptors (optional)
    // Supplied by the host application. When present and PermissionCallback is
    // set, they are activated only for the duration of each CallToolAsync call
    // so that ordinary session IO is never gated.
    private readonly InterceptingFileSystem? _fileSystem;
    private readonly InterceptingNetworkHandler? _networkHandler;
    private int _currentDepth;
    private string? _pendingDraft;
    private readonly System.Text.StringBuilder _responseBuffer = new();
    private readonly StreamingToolMarkupFilter _markupFilter = new();
    private string _thinkTail = "";
    private bool _inThinkBlock;
    private readonly IPromptPreProcessor? _preProcessor;
    private readonly IPromptPostProcessor? _postProcessor;
    private readonly IProgress<float>? _progress;
    private readonly ModelMetaData? _meta;
    private readonly ToolCallFormat _toolCallFormat;

    /// <summary>
    /// Role used to feed a tool's result back into the history for the next
    /// generation pass. For native function-calling models (Qwen) the result is
    /// a <see cref="ChatRole.Tool"/> turn rendered as the template's tool block
    /// (<c>&lt;|im_start|&gt;tool</c>), which is what those models were trained to
    /// continue from; a mid-conversation system block reads as a stray system
    /// message and they respond as if no result ever arrived. Other formats keep
    /// the legacy system-message framing.
    /// </summary>
    private ChatRole ResultRole => _toolCallFormat is ToolCallFormat.Qwen or ToolCallFormat.QwenXml or ToolCallFormat.Mistral
        ? ChatRole.Tool
        : ChatRole.System;

    /// <summary>
    /// Optional callback fired during <see cref="WarmupPrefillAsync"/> with the
    /// overall fraction (0..1) of the initial prompt prefilled. Lets the loading
    /// view surface "Prefilling X%" during session startup instead of jumping
    /// from 15% to done. Set null to suppress.
    /// </summary>
    public Action<double>? PrefillProgress { get; set; }
    private readonly IKVCache[]? _caches;
    /// <summary>
    /// Optional accelerator-backed inference engine. When present,
    /// <see cref="InitializeChat"/> builds an <see cref="EngineGenerator{K}"/> around it
    /// instead of the generic builder, and session snapshots round-trip through the
    /// engine's whole-cache <see cref="IInferenceEngine.ExportCache"/>/
    /// <see cref="IInferenceEngine.ImportCache"/> APIs. Ownership follows the generator:
    /// <see cref="EngineGenerator{T}.Dispose"/> disposes the engine.
    /// </summary>
    private readonly IInferenceEngine? _engine;
    private readonly bool _hasEngine;

    /// <summary>
    /// Resolves the live KV cache array — either the explicitly-passed
    /// <see cref="_caches"/> or, when null (factory path), the caches
    /// owned by the generator after <see cref="InitializeChat"/>.
    /// </summary>
    private IKVCache[]? ActiveCaches => _caches ?? _generator?.Caches?.ToArray();

    private readonly int? _seed;
    private readonly int? _maxCacheLen;
    /// <summary>
    /// Dedicated generator and cache for one-shot sub-agent delegation. Keeping
    /// it separate means a sub-agent run never resets the parent conversation's
    /// KV cache. Created lazily and bounded to the sub-agent prompt.
    /// </summary>
    private IGenerator<K>? _subAgentGenerator;
    private int _subAgentCacheLen;
    private string _userName = "User";
    private CancellationTokenSource? _turnCts;
    /// <summary>
    /// KV-cache snapshot restored from a saved session. Consumed (and
    /// nulled) by <see cref="WarmupPrefillAsync"/> when the prompt hash
    /// matches, allowing the prefill to be skipped entirely.
    /// </summary>
    private KVCacheSnapshot? _pendingKvCacheSnapshot;
    /// <summary>
    /// Fractions (0..1) reported by <see cref="IGenerator{T}.PrefillProgress"/>
    /// during the generator's synchronous chunked-prefill phase. Drained into
    /// <see cref="ChatStatus.Updating"/> stream entries at the top of the main
    /// generation loop so the UI can display "Prefilling NN.NN%".
    /// </summary>
    private readonly ConcurrentQueue<double> _prefillProgressQueue = new();


    // Permission gate
    /// <summary>
    /// Callback invoked when a tool call attempts file system or network IO.
    /// When <see langword="null"/> <see cref="ToolPermission.Never"/> is returned.
    /// Receives a <see cref="ToolPermissionContext"/> describing the actual access
    /// attempt (path or URL, category, tool name, model arguments) and returns:
    /// <list type="bullet">
    ///   <item><see cref="ToolPermission.Always"/> — permit the access immediately.</item>
    ///   <item><see cref="ToolPermission.Ask"/>   — block until the user confirms.
    ///         The callback is responsible for surfacing UI and resolving to
    ///         <see cref="ToolPermission.Always"/> or <see cref="ToolPermission.Never"/>
    ///         before returning.</item>
    ///   <item><see cref="ToolPermission.Never"/> — deny the access; the tool receives
    ///         an <see cref="UnauthorizedAccessException"/> or
    ///         <see cref="System.Net.Http.HttpRequestException"/> and the model is given
    ///         an error result.</item>
    /// </list>
    /// </summary>
    public readonly Func<ToolPermissionContext, Task<ToolPermission>> PermissionCallback;
    private readonly bool _hasPermissionPolicy;

    /// <summary>
    /// Optional external tool-call interceptor. When set, every tool call the
    /// model makes is routed through this delegate before the native agent
    /// dispatches it — see <see cref="IChatSession.ProcessToolRequest"/> for
    /// the <see cref="ToolRequestOutcome"/> semantics. Null restores the
    /// built-in agent loop that dispatches every tool call itself.
    /// </summary>
    public Func<string, JsonObject, CancellationToken, Task<ToolRequestResult>>? ProcessToolRequest { get; set; }

    /// <param name="fileSystem">
    /// Optional <see cref="InterceptingFileSystem"/> wrapping your real
    /// <c>System.IO.Abstractions.FileSystem</c>. When provided and
    /// <see cref="PermissionCallback"/> is set, every file-system access made by a
    /// tool call is gated through the callback.
    /// </param>
    /// <param name="networkHandler">
    /// Optional <see cref="InterceptingNetworkHandler"/> wrapping your real
    /// <see cref="HttpMessageHandler"/>. When provided and
    /// <see cref="PermissionCallback"/> is set, every outbound HTTP request made by a
    /// tool call is gated through the callback.
    /// </param>
    /// <param name="disposeModel">
    /// Whether disposing the session also disposes the <see cref="Transformer"/>
    /// passed in. Defaults to <see langword="false"/>: the caller constructed the
    /// model, so the caller owns it, and multiple sessions can share one loaded
    /// model. Pass <see langword="true"/> only to hand ownership over.
    /// </param>
    public int MaxToolCallsPerTurn { get; set; } = 10;
    /// <summary>Maximum sub-agent nesting depth. Default 2. Reached when both parent and one sub-agent are active.</summary>
    public int MaxAgentDepth { get; set; }
    /// <summary>
    /// Tool-call parsing policy. <see cref="ToolCallRecoveryMode.Lenient"/>
    /// (the default) runs a structural recovery pass only after the strict
    /// format parser fails.
    /// </summary>
    public ToolCallRecoveryMode ToolCallRecovery { get; set; } = ToolCallRecoveryMode.Lenient;
    public ChatSession(
        Transformer model,
        Tokenizer tokenizer,
        ModelMetaData? meta = null,
        IAgentBuilder? agentBuilder = null,
        IPromptPreProcessor? preProcessor = null,
        IPromptPostProcessor? postProcessor = null,
        IProgress<float>? progress = null,
        Func<ToolPermissionContext, Task<ToolPermission>>? permissions = null,
        IKVCache[]? caches = null,
        IChatPromptFormatter? formatter = null,
        int? seed = null,
        bool disposeModel = false,
        int? maxCacheLen = null,
        IInferenceEngine? engine = null,
        ToolCallFormat? toolCallFormat = null,
        Func<IGenerator<K>>? generatorFactory = null,
        InterceptingFileSystem? fileSystem = null,
        InterceptingNetworkHandler? networkHandler = null,
        IGeneratorBuilderConfigurator? configureBuilder = null)
    {
        ArgumentNullException.ThrowIfNull(tokenizer);
        ArgumentNullException.ThrowIfNull(model);
        _model = model;
        _tokenizer = tokenizer;
        _meta = meta;
        _agentBuilder = agentBuilder;
        _preProcessor = preProcessor;
        _postProcessor = postProcessor;
        _progress = progress;
        _caches = caches;
        _engine = engine;
        _generatorFactory = generatorFactory;
        _configureBuilder = configureBuilder;
        _hasEngine = engine is not null;
        _seed = seed;
        _disposeModel = disposeModel;
        _toolCallFormat = toolCallFormat ?? ToolCallFormatDetector.Resolve(_meta, _tokenizer);
        _agentBuilder?.CallFormat = _toolCallFormat;
        if (_agentBuilder is not null && ToolDefinitionsJson is null)
            ToolDefinitionsJson = _agentBuilder.ToolDefinitions.ToJsonString();
        MaxAgentDepth = _agentBuilder?.MaxAgentDepth ?? 2;
        _addBos = ModelMetaData.ResolveAddBos(meta, tokenizer.UseSentencePieceMerge);
        _addEos = ModelMetaData.ResolveAddEos(meta);
        _formatterOverride = formatter;
        _maxCacheLen = maxCacheLen;
        _hasPermissionPolicy = permissions is not null;
        PermissionCallback = permissions ?? new Func<ToolPermissionContext, Task<ToolPermission>>(async (ctx) => { await Task.CompletedTask; return ToolPermission.Never; });
        _fileSystem = fileSystem ?? new InterceptingFileSystem();
        _networkHandler = networkHandler ?? new InterceptingNetworkHandler();
    }

    /// <inheritdoc />
    public IFileSystem FileSystem => _fileSystem
        ?? throw new InvalidOperationException("The file-system gate is not available.");

    /// <inheritdoc />
    public HttpMessageHandler NetworkHandler => _networkHandler
        ?? throw new InvalidOperationException("The network gate is not available.");

    public void InitializeChat(IProgress<float>? progress = null)
    {
        progress ??= _progress;
        if (_initialized) return;

        progress?.Report(0f);
        _formatter = _formatterOverride ?? ChatPromptFormatterFactory.Create(_meta, _tokenizer);
        // A template that renders the tool definitions itself makes the system-prompt
        // list redundant; formatters that ignore toolsJson keep the full list.
        if (_agentBuilder is not null)
            _agentBuilder.ToolListInPrompt = _formatter?.RendersTools != true;
        progress?.Report(0.08f);

        progress?.Report(0.10f);
        _generator = _generatorFactory?.Invoke()
            ?? (_engine is null
                ? CreateBuilderGenerator(_caches, _maxCacheLen)
                : new EngineGenerator<K>(_engine, _tokenizer, _addBos, _addEos, _model.Config.NumLogicalLayers, _seed));
        ArgumentNullException.ThrowIfNull(_generator);
        // Chunked-prefill progress: queued on the calling thread during the
        // generator's synchronous prefill phase, then drained into
        // ChatStatus.Updating entries at the start of the main stream loop so
        // the UI can show "Prefilling NN.NN%" instead of appearing stuck.
        _generator.PrefillProgress = p => _prefillProgressQueue.Enqueue(p);
        progress?.Report(0.40f);

        if (_agentBuilder != null) AddAgentMessages();
        progress?.Report(0.55f);

        // Warm up: encode the system prompt to ensure tokenizer is ready
        _tokenizer.Encode("", _addBos, _addEos);
        progress?.Report(0.60f);

        _initialized = true;
    }

    /// <summary>
    /// Prefills the initial prompt (system prompt + tools) into the generator's
    /// KV cache after <see cref="InitializeChat"/> completes. Reports chunked
    /// progress (0..1) via <see cref="PrefillProgress"/> so the loading view
    /// can surface "Prefilling X%" during startup. Call this before
    /// <see cref="GetSnapshot"/> so the saved snapshot carries a warmed KV cache
    /// (otherwise <see cref="ChatSessionSnapshot.KVCache"/> is null and the next
    /// load must prefill from scratch).
    /// When a <see cref="KVCacheSnapshot"/> was restored via
    /// <see cref="LoadSnapshot"/> and its prompt hash matches the freshly-built
    /// prompt, the prefill is skipped and the cache is restored directly — the
    /// first user turn then extends it incrementally as usual.
    /// </summary>
    public async Task WarmupPrefillAsync()
    {
        EnsureInitialized();
        string prompt = BuildPrompt();
        // BuildPrompt already renders the BOS token text when the model wants
        // one, and real turns encode with addBos:false. Encoding it again here
        // produced a warmed cache beginning [BOS,BOS,...], which never matched
        // the first real prompt and forced a full prefill.
        int[] promptToks = _tokenizer.Encode(prompt, addBos: false, addEos: false);
        if (promptToks.Length == 0) return;

        // The rendered prompt ends with the assistant generation header, which
        // the first real turn places after a user message. Warm only the part
        // that stays identical once a turn is appended; the header never matches.
        promptToks = StablePromptPrefix(promptToks);
        if (promptToks.Length == 0) return;

        // Trim to the model's context window so small-context checkpoints
        // (e.g. MaxSeqLen=256 from training defaults) don't overflow RoPE.
        int maxContext = MaxTokens;
        if (maxContext > 0 && promptToks.Length > maxContext)
        {
            int start = promptToks.Length - maxContext;
            var trimmed = GC.AllocateUninitializedArray<int>(maxContext);
            promptToks.AsSpan(start, maxContext).CopyTo(trimmed);
            promptToks = trimmed;
        }

        // Import a restored snapshot instead of re-prefilling what it already holds.
        bool restoredPrefix = false;
        // A generator with no cache of its own (the batched adapter) cannot adopt
        // a snapshot: its cache rows belong to the batch, not this session.
        bool canRestore = _hasEngine || _caches is not null || _generator!.CacheTokens is not null;
        if (canRestore && _pendingKvCacheSnapshot is { } cached)
        {
            bool shapeMatches = _hasEngine
                ? cached.Layers.Count == _model.Config.NumLogicalLayers
                : cached.Layers.Count == (ActiveCaches?.Length ?? 0);

            if (shapeMatches)
            {
                string currentHash = KVCacheSnapshot.HashPromptTokens(promptToks);
                bool exact = string.Equals(currentHash, cached.PromptHash, StringComparison.OrdinalIgnoreCase);

                // Reuse the longest shared prefix, not just an exact match or a
                // snapshot that is already a full prefix: the cache of a finished
                // turn ends at the generated tokens, whose last id is not part of
                // how the next prompt renders the same history (stop/EOS). Taking
                // the common prefix and truncating to it is what makes reuse
                // possible at all; an exact match is just the common case of it.
                int common = cached.PromptTokens is { Length: > 0 } cachedTokens
                    ? CommonPrefixLength(cachedTokens, promptToks)
                    : exact ? promptToks.Length : 0;

                if (common > 0 && (exact || common >= MinimumPrefixReuseTokens))
                {
                    _generator!.ResetCache();
                    if (_hasEngine && _engine is not null)
                        _engine.ImportCache(cached);
                    else
                    {
                        var ac = ActiveCaches!;
                        for (int i = 0; i < ac.Length && i < cached.Layers.Count; i++)
                            ac[i].RestoreBytes(cached.Layers[i]);
                    }

                    // The restored state may be longer than the shared prefix; cut
                    // it back and move the position there so the suffix prefills at
                    // the right offset.
                    _generator.TruncateCache(common);
                    _generator.SetCacheTokens(promptToks[..common]);
                    _pendingKvCacheSnapshot = null;

                    promptToks = promptToks[common..];
                    if (promptToks.Length == 0)
                    {
                        PrefillProgress?.Invoke(1.0);
                        return;
                    }

                    restoredPrefix = true;
                }
            }

            _pendingKvCacheSnapshot = null;
        }

        if (!restoredPrefix) _generator!.ResetCache();
        var warmupCfg = new SamplingConfig { Temperature = 0, TopK = 1 };
        var warmupGen = new GenerationConfig { MaxNewTokens = 0, Stream = false };
        _prefillProgressQueue.Clear();
        _generator.PrefillProgress = p =>
        {
            _prefillProgressQueue.Enqueue(p);
            PrefillProgress?.Invoke(p);
        };
        await foreach (var _ in _generator.GenerateFromTokensAsync(promptToks, warmupCfg, warmupGen)) { }
        _generator.PrefillProgress = p => _prefillProgressQueue.Enqueue(p);
    }

    /// <summary>
    /// How much of a restored cache must line up before importing it is worth the
    /// copy. Below this the import costs more than the prefill it saves, and a
    /// token or two of overlap is usually a shared header, not conversation.
    /// </summary>
    private const int MinimumPrefixReuseTokens = 16;

    private static int CommonPrefixLength(ReadOnlySpan<int> a, ReadOnlySpan<int> b)
    {
        int n = Math.Min(a.Length, b.Length), i = 0;
        while (i < n && a[i] == b[i]) i++;
        return i;
    }

    /// <summary>
    /// Leading tokens of <paramref name="promptToks"/> that a real turn will also
    /// produce. Found by rendering the prompt with a probe user turn appended and
    /// taking the token-level common prefix, so it holds for any formatter.
    /// </summary>
    private int[] StablePromptPrefix(int[] promptToks)
    {
        const string probe = "\u0001";
        _history.Add(new ChatMessage { Role = ChatRole.User, Content = probe });
        InvalidateHistoryCache();
        int[] probeToks;
        try
        {
            probeToks = _tokenizer.Encode(BuildPrompt(), addBos: false, addEos: false);
        }
        finally
        {
            _history.RemoveAt(_history.Count - 1);
            InvalidateHistoryCache();
        }

        int n = Math.Min(promptToks.Length, probeToks.Length), i = 0;
        while (i < n && promptToks[i] == probeToks[i]) i++;
        return i == promptToks.Length ? promptToks : promptToks[..i];
    }

    private void EnsureInitialized()
    {
        if (!_initialized) InitializeChat();
    }

    public IGenerator<K> Generator
    {
        get
        {
            EnsureInitialized();
            return _generator!;
        }
    }

    /// <summary>Test hook: the dedicated sub-agent generator, once delegation ran.</summary>
    internal IGenerator<K>? SubAgentGeneratorForTests => _subAgentGenerator;
    public Tokenizer Tokenizer => _tokenizer;
    public Transformer Model => _model;
    public IReadOnlyList<ChatMessage> History => _filteredHistoryCache ??= [.. _history.Where(p => p.Role != ChatRole.System)];

    /// <summary>Every message, system messages included. For tests that check what the model was given.</summary>
    internal IReadOnlyList<ChatMessage> RawHistoryForTests => _history;
    public IChatPromptFormatter? Formatter => _formatter;

    public int MaxTokens { get; set; } = 2048;
    /// <summary>Max generation tokens. Defaults to 256 so context trimming leaves room.</summary>
    public int MaxNewTokens { get; set; } = 256;
    /// <summary>
    /// Low values (0.1–0.3): Makes the AI predictable, focused, and accurate, which is best for facts or code.
    /// High values (0.8–1.5): Increases randomness and creativity, which is ideal for storytelling or brainstorming.
    /// </summary>
    public float Temperature { get; set; } = 0.0f;
    /// <summary>
    /// Top-K restricts the model's word choice to a fixed number (K) of the most likely next words.
    /// How it works: 
    /// If K = 40, the model picks only from the 40 highest-scoring words, throwing away all other words in its dictionary.
    /// Effect: A low K makes text predictable and safe. A high K allows for more variety, but can occasionally let in weird or off-topic words.
    /// </summary>
    public int TopK { get; set; } = 20;
    /// <summary>
    /// Top-P restricts word choice based on a cumulative probability threshold (P).
    /// How it works: If P = 0.90, the model adds up the probabilities of the best words from highest to lowest until the total reaches 90%, and only picks from that group.
    /// Effect: It is dynamic. When the AI is very sure of what to say next, the pool shrinks to just 1 or 2 words. 
    /// When the AI is unsure, the pool automatically grows to include more creative options.
    /// </summary>
    public float TopP { set; get; } = 0.85f;
    /// <summary>
    /// Reduces probability: Lowers the score of any word or token that already appeared.
    /// Values: Usually ranges from 1.0 (no penalty) up to 1.5 or higher. Higher numbers force more word variety.
    /// Downside: Setting it too high can break normal grammar and ruin punctuation
    /// </summary>
    public float RepetitionPenalty { get; set; } = 1.1f;
    /// <summary>
    /// Lookback limit: Counts the exact number of recent tokens the AI checks.
    /// Scope control: A window of 512 means the model checks the last 512 tokens generated for repeats.
    /// Setting it to 0 turns the window off, while setting it too high can slow down generation or penalize words needed for structural coherence.
    /// </summary>
    public int RepetitionWindow { get; set; } = 32;
    /// <summary>
    /// Prompt-lookup drafting for replies (see <see cref="GenerationConfig.PromptLookupDraft"/>):
    /// max tokens guessed from the conversation per verification pass, 0 = off. Sub-agent and
    /// summary generations do not use it.
    /// </summary>
    public int PromptLookupDraft { get; set; }
    /// <summary>
    /// MTP (NextN) drafting for replies (see <see cref="GenerationConfig.MtpDraft"/>):
    /// verifies a drafted chain in one forward. Off by default and ignored by
    /// models without an MTP head. Takes precedence over
    /// <see cref="PromptLookupDraft"/> when both are enabled.
    /// </summary>
    public bool MtpDraft { get; set; }
    /// <summary>
    /// Longest MTP draft chain per verification forward, clamped to
    /// 1..<see cref="GenerationConfig.MaxMtpDraftTokens"/>. Only used when
    /// <see cref="MtpDraft"/> is true.
    /// </summary>
    public int MtpDraftTokens { get; set; } = GenerationConfig.Default.MtpDraftTokens;
    /// <summary>Token IDs that stop generation. Defaults to EOS if not set.</summary>
    public IReadOnlyList<int>? StopTokenIds { get; set; }
    /// <summary>Text strings that stop generation when matched in the decoded output.</summary>
    public IReadOnlyList<string>? StopStrings { get; set; }
    private string? _grammar;
    /// <summary>
    /// Optional GBNF grammar constraining every generation this session performs.
    /// Setting it invalidates any cached compiled grammar.
    /// </summary>
    public string? Grammar
    {
        get => _grammar;
        set
        {
            _grammar = value;
            _compiledGrammar = null;
            _compiledGrammarText = null;
        }
    }
    private GbnfGrammar? _compiledGrammar;
    private string? _compiledGrammarText;

    /// <summary>
    /// Builds a constraint for the current <see cref="Grammar"/>, or null when
    /// none is set. The compiled grammar is cached until the text changes.
    /// </summary>
    private IGrammarConstraint? CreateGrammarConstraint()
    {
        if (string.IsNullOrWhiteSpace(_grammar))
            return null;
        if (_compiledGrammar is null || !string.Equals(_compiledGrammarText, _grammar, StringComparison.Ordinal))
        {
            _compiledGrammar = GbnfGrammar.Parse(_grammar);
            _compiledGrammarText = _grammar;
        }
        var stopIds = StopTokenIds ?? _tokenizer.GetEndOfGenerationIds();
        return _compiledGrammar.CreateConstraint(TokenByteTable.Get(_tokenizer), stopIds);
    }

    public bool ShowThinking { get; set; } = true;
    /// <summary>
    /// Value of the <c>enable_thinking</c> chat-template variable (checked by
    /// Qwen3-style templates). Defaults to <see langword="false"/> so those
    /// models emit an empty reasoning block and answer directly instead of
    /// streaming visible chain-of-thought before the response.
    /// </summary>
    public bool EnableThinking { get; set; }
    /// <summary>JSON array of tool/function definitions (from AgentBuilder.ToolDefinitions).</summary>
    public string? ToolDefinitionsJson { get; set; }
    public string UserName { get => _userName; set => _userName = value ?? "User"; }
    public float? TokensPerSecond { get; private set; }
    public float? TimeToFirstToken { get; private set; }


    public void AddMessage(ChatRole role, string content)
    {
        ThrowIfDisposed();
        _history.Add(new ChatMessage { Role = role, Content = content });
        InvalidateHistoryCache();
    }
    public void AddMessage(ChatMessage message)
    {
        ThrowIfDisposed();
        _history.Add(message);
        InvalidateHistoryCache();
    }

    /// <summary>
    /// Inserts the agent's standalone system prompts (embedded defaults) at the
    /// top of the history, then the synthesized agent prompt.
    /// </summary>
    private void AddAgentMessages()
    {
        ThrowIfDisposed();
        if (_agentBuilder == null) return;
        foreach (string prompt in _agentBuilder.AdditionalSystemPrompts)
        {
            _history.Add(new ChatMessage { Role = ChatRole.System, Content = prompt });
        }
        _history.Add(new ChatMessage { Role = ChatRole.System, Content = _agentBuilder.BuildAgentPrompt() });
        InvalidateHistoryCache();
    }

    public string GetFormattedPrompt()
    {
        ThrowIfDisposed();
        return BuildPrompt();
    }

    public void ClearHistory()
    {
        _history.Clear();
        InvalidateHistoryCache();
        _pendingDraft = null;
        if (_agentBuilder != null) AddAgentMessages();
        _generator.ResetCache();
    }

    public void ResetCaches()
    {
        EnsureInitialized();
        _generator.ResetCache();
    }

    /// <summary>
    /// Applies a <see cref="SamplingConfig"/>'s temperature, top-k and top-p to
    /// the session, and keeps the agent's declared config in step (when one is
    /// present) so the personality it bakes into the system prompt matches what
    /// the session actually samples with. Seed is fixed at generator construction
    /// and min-p is not surfaced on the session, so neither is changed here.
    /// </summary>
    public void SetSamplingConfig(SamplingConfig config)
    {
        ArgumentNullException.ThrowIfNull(config);
        Temperature = config.Temperature;
        TopK = config.TopK;
        TopP = config.TopP;
        if (_agentBuilder is AgentBuilder agent)
            agent.SamplingConfig = config;
    }

    /// <summary>
    /// Applies a <see cref="GenerationConfig"/>'s max-new-tokens, repetition
    /// penalty/window and (when present) stop tokens/strings to the session.
    /// </summary>
    public void SetGenerationConfig(GenerationConfig config)
    {
        ArgumentNullException.ThrowIfNull(config);
        MaxNewTokens = config.MaxNewTokens;
        RepetitionPenalty = config.RepetitionPenalty;
        RepetitionWindow = config.RepetitionWindow;
        PromptLookupDraft = config.PromptLookupDraft;
        MtpDraft = config.MtpDraft;
        MtpDraftTokens = config.MtpDraftTokens;
        if (config.StopTokenIds.Count > 0)
            StopTokenIds = config.StopTokenIds;
        if (config.StopStrings.Count > 0)
            StopStrings = config.StopStrings;
    }

    /// <summary>
    /// Test hook: primes the generator's physical KV cache with
    /// <paramref name="prefixToks"/> so tests can drive the incremental-prefill
    /// path with a cache prefix of their choosing instead of relying on a
    /// tokenizer that round-trips sampled ids.
    /// </summary>
    internal async Task PrimeIncrementalCacheForTestAsync(int[] prefixToks)
    {
        EnsureInitialized();
        _generator.ResetCache();
        var sampleCfg = new SamplingConfig { Temperature = 0, TopK = 1 };
        var genCfg = new GenerationConfig { MaxNewTokens = 0, Stream = false };
        await foreach (var _ in _generator.GenerateFromTokensAsync(prefixToks, sampleCfg, genCfg)) { }
    }
    /// <summary>
    /// Returns true when the rendered prompt ends inside an unclosed &lt;think&gt;
    /// tag.  Used to seed <see cref="_inThinkBlock"/> before generation starts,
    /// since Qwen3 and DeepSeek-R1 templates emit &lt;think&gt;\n as part of the
    /// assistant prefix — the model never generates the opening tag, so a
    /// stream-only check would never fire.
    /// </summary>
    private bool PromptContainsUnclosedThinkTag()
    {
        string prompt = BuildPrompt();
        int lastOpen = prompt.LastIndexOf("<think>", StringComparison.Ordinal);
        int lastClose = prompt.LastIndexOf("</think>", StringComparison.Ordinal);
        return lastOpen > lastClose;
    }

    private string BuildPrompt()
    {
        if (ToolDefinitionsJson is null && _agentBuilder is not null)
            ToolDefinitionsJson = _agentBuilder.ToolDefinitions.ToJsonString();

        if (_formatter is not null)
            return _formatter.Format(GetPromptHistory(), _tokenizer, _addBos, EnableThinking, ToolDefinitionsJson);

        var sb = new System.Text.StringBuilder();

        if (_addBos && _tokenizer.BosId >= 0)
            sb.Append(_tokenizer.IdToToken(_tokenizer.BosId));

        foreach (var msg in GetPromptHistory())
        {
            if (msg.Ignore) continue;
            var prefix = msg.Role switch
            {
                ChatRole.System => "system: ",
                ChatRole.Agent => "assistant: ",
                ChatRole.User => "user: ",
                ChatRole.Tool => "tool: ",
                _ => ""
            };
            sb.Append(prefix);
            sb.Append(msg.Content);
            sb.Append('\n');
        }
        sb.Append("assistant: ");
        return sb.ToString();
    }

    private IReadOnlyList<ChatMessage> GetPromptHistory()
    {
        if (EnableThinking)
            return _history;

        if (_promptHistoryCache is not null)
            return _promptHistoryCache;

        var list = new List<ChatMessage>(_history.Count);
        foreach (var msg in _history)
        {
            if (msg.Ignore) continue;
            if (msg.Role == ChatRole.Agent)
            {
                list.Add(new ChatMessage
                {
                    Role = msg.Role,
                    Content = ChatSession<T, K>.StripThinking(msg.Content),
                    Name = msg.Name,
                    Timestamp = msg.Timestamp,
                    IsPinned = msg.IsPinned,
                    Ignore = msg.Ignore,
                    Metadata = msg.Metadata,
                    Artifacts = msg.Artifacts
                });
            }
            else
            {
                list.Add(msg);
            }
        }
        _promptHistoryCache = list;
        return list;
    }

    private int[] TrimToFitContext(int[] promptToks)
    {
        int contextBudget = MaxTokens - MaxNewTokens;
        if (contextBudget <= 0) contextBudget = MaxTokens / 2;
        if (promptToks.Length <= contextBudget)
            return promptToks;

        // Phase 1: importance-scored message-level eviction
        var candidates = new List<(ChatMessage Message, double Importance, DateTime Timestamp)>();
        foreach (var msg in _history)
        {
            if (msg.IsPinned) continue;
            if (msg.Role == ChatRole.System
                && !msg.Content.StartsWith("Tool result:", StringComparison.Ordinal))
            {
                // System prompts carry the role, rules and tool schema. Evicting
                // them is why long tool sessions silently stop calling tools.
                continue;
            }
            if (msg.Role == ChatRole.System && msg.Metadata?.TryGetValue("type", out var t) == true && t == "resume_draft")
                continue;

            double importance = 0.5;
            if (msg.Metadata?.TryGetValue("importance_score", out var s) == true)
                if (double.TryParse(s, out var metaImportance)) importance = metaImportance;

            candidates.Add((msg, importance, msg.Timestamp));
        }

        candidates.Sort(static (a, b) =>
        {
            int cmp = a.Importance.CompareTo(b.Importance);
            return cmp != 0 ? cmp : a.Timestamp.CompareTo(b.Timestamp);
        });

        foreach (var (msg, _, _) in candidates)
        {
            if (promptToks.Length <= contextBudget) break;
            int idx = _history.IndexOf(msg);
            if (idx < 0) continue;

            _history.RemoveAt(idx);
            InvalidateHistoryCache();

            promptToks = _tokenizer.Encode(BuildPrompt(), addBos: false, addEos: false);
        }

        // Phase 2: token-level truncation from end as last resort
        if (promptToks.Length > contextBudget)
        {
            int start = promptToks.Length - contextBudget;
            var subset = GC.AllocateUninitializedArray<int>(contextBudget);
            promptToks.AsSpan(start, contextBudget).CopyTo(subset);
            promptToks = subset;
            // Cutting tokens from the front means nothing resident in the KV
            // cache lines up with this any more; the prefix match in
            // FeedForPrompt sees that and rebuilds from scratch.
        }

        return promptToks;
    }

    /// <summary>
    /// Decides what to feed the generator for <paramref name="promptToks"/>, the
    /// full prompt as rendered now. Whatever the KV cache already holds for the
    /// leading tokens is kept and only the rest is fed: the cache is compared
    /// token by token against the prompt (<see cref="IGenerator{T}.CacheTokens"/>),
    /// truncated to the common prefix, and generation resumes from there.
    ///
    /// Comparing tokens rather than remembering "what we sent last turn" is what
    /// makes this hold for every formatter and every history edit at once. A
    /// second turn under ChatML extends the previous prompt plus the response the
    /// model itself generated, so almost everything matches. Compaction, an
    /// evicted message, thinking stripped from an assistant turn, or a response
    /// that re-tokenises differently from how it was generated all just move the
    /// divergence point earlier, and only what follows it is recomputed. A cache
    /// the generator cannot vouch for (null) or one with nothing in common is
    /// reset and the whole prompt is fed.
    ///
    /// At least one token is always fed, even when the cache already covers the
    /// whole prompt: the generator needs a forward pass to have logits to sample.
    /// </summary>
    private int[] FeedForPrompt(int[] promptToks)
    {
        var cached = _generator!.CacheTokens;
        int keep = 0;
        if (cached is not null)
        {
            int limit = Math.Min(cached.Count, promptToks.Length - 1);
            while (keep < limit && cached[keep] == promptToks[keep]) keep++;
        }

        if (keep == 0)
        {
            _generator.ResetCache();
            return promptToks;
        }

        // A recurrent cache (short-conv) cannot rewind to an earlier prefix: its
        // state summarises everything it has seen. Rebuild from scratch instead.
        // Truncating to the same length is a no-op, so an exact extension is safe.
        if (keep < cached!.Count)
        {
            for (int i = 0; i < _generator.Caches.Count; i++)
            {
                if (_generator.Caches[i].SupportsTruncate) continue;
                _generator.ResetCache();
                return promptToks;
            }
        }

        _generator.TruncateCache(keep);
        return promptToks[keep..];
    }

    public async ValueTask DisposeAsync()
    {
        if (_disposed) return;
        _disposed = true;
        await Task.CompletedTask;
        // The generator exists only after InitializeChat; a session disposed before that
        // still has to release the model it was given.
        _subAgentGenerator?.Dispose();
        _generator?.Dispose();
        if (_disposeModel)
            _model.Dispose();
    }

private void ThrowIfDisposed()
        => ObjectDisposedException.ThrowIf(_disposed, typeof(ChatSession<T, K>).Name);
    private void InvalidateHistoryCache()
    {
        _filteredHistoryCache = null;
        _promptHistoryCache = null;
    }

    private static string StripThinking(string text)
    {
        if (string.IsNullOrWhiteSpace(text)) return text;

        // Remove all <think>...</think> blocks
        var result = RegexGenerated.ThinkingBlocks.Replace(text,string.Empty);// Regex.Replace(text, @"<think>.*?</think>", "", RegexOptions.Singleline);

        // Also trim trailing garbage characters often seen at the end of LLM responses (e.g. EOS tokens decoded as symbols)
        return result.TrimEnd('\uFFFD', '\u0000', '\u0001', '\u0002', '\u0003').Trim();
    }

    private static IReadOnlyList<string> MergeStopStrings(
        IReadOnlyList<string>? formatter, IReadOnlyList<string>? session)
    {
        if (session is { Count: > 0 } && formatter is { Count: > 0 })
            return formatter.Concat(session).Distinct().ToList();
        return session ?? formatter ?? [];
    }

    /// <summary>
    /// True when the accumulated response ends in a complete native tool call for
    /// a registered tool. Used to stop decode as soon as the call closes.
    /// </summary>
    private bool TryGetCompleteRegisteredToolCall(out JsonObject? call)
    {
        call = null;
        if (_agentBuilder is null) return false;
        string text = _responseBuffer.ToString().TrimEnd();
        if (text.Length == 0) return false;
        // A QwenXml call is complete at its closing tag, with or without the
        // <tool_call> wrapper the model may omit.
        bool complete = _toolCallFormat == ToolCallFormat.QwenXml
            ? text.EndsWith("</tool_call>", StringComparison.Ordinal)
              || text.EndsWith("</function>", StringComparison.Ordinal)
            : text[^1] == '}';
        if (!complete) return false;
        if (!TryParseCall(text, out var parsed) || parsed is null) return false;
        string name = parsed["tool"]?.GetValue<string>() ?? "";
        if (!_agentBuilder.RegisteredToolNames.Contains(name)) return false;
        call = parsed;
        return true;
    }

    /// <summary>
    /// Parses the active format and, for QwenXml, converts string parameters to
    /// the JSON types the registered tool's schema declares.
    /// </summary>
    private bool TryParseCall(string text, out JsonObject? parsed)
    {
        if (TryParseToolCall(text, _toolCallFormat, out parsed) && parsed is not null)
        {
            if (_toolCallFormat == ToolCallFormat.QwenXml)
                parsed = CoerceXmlCall(parsed);

            // A strict parse that names an unregistered tool keeps the old
            // behaviour (dispatch reports the unknown tool) unless recovery can
            // resolve an alias or infer the intended tool.
            if (ToolCallRecovery == ToolCallRecoveryMode.Strict
                || IsRegisteredToolName(parsed["tool"]))
            {
                parsed = CanonicalizeArguments(parsed);
                return true;
            }

            if (TryRecoverToolCall(text, out var recovered) && recovered is not null)
            {
                parsed = CanonicalizeArguments(recovered);
                return true;
            }

            return true;
        }

        if (ToolCallRecovery != ToolCallRecoveryMode.Strict
            && _toolCallFormat != ToolCallFormat.None
            && _agentBuilder is not null
            && TryRecoverToolCall(text, out parsed)
            && parsed is not null)
        {
            parsed = CanonicalizeArguments(parsed);
            return true;
        }

        parsed = null;
        return false;
    }

    private bool IsRegisteredToolName(JsonNode? nameNode)
    {
        if (_agentBuilder is null) return false;
        if (nameNode is not JsonValue value || !value.TryGetValue<string>(out var name))
            return false;
        return _agentBuilder.RegisteredToolNames.Contains(name, StringComparer.OrdinalIgnoreCase);
    }

    private bool IsRegisteredToolName(string? name)
        => name is not null
            && _agentBuilder is not null
            && _agentBuilder.RegisteredToolNames.Contains(name, StringComparer.OrdinalIgnoreCase);

    /// <summary>
    /// Structural recovery for a tool call the strict parser could not read.
    /// Finds a JSON object in prose or a fenced block, normalizes the
    /// tool/arguments envelope, and resolves or infers a registered tool. It
    /// never reads a call out of free-form prose and never invents arguments.
    /// </summary>
    private bool TryRecoverToolCall(string text, out JsonObject? parsed)
    {
        parsed = null;
        foreach (var candidate in EnumerateJsonCandidates(text))
        {
            if (!TryParseJsonObject(candidate, out var source) || source is null)
            {
                if (!TryParseLooseJsonObject(candidate, out source) || source is null)
                    continue;
            }

            if (!TryNormalizeRecoveredCall(source, out var call) || call is null)
                continue;

            parsed = call;
            return true;
        }
        return false;
    }

    private static IEnumerable<string> EnumerateJsonCandidates(string text)
    {
        if (string.IsNullOrWhiteSpace(text)) yield break;

        // Fenced blocks first: ```json { ... } ```
        int search = 0;
        while (search < text.Length)
        {
            int fence = text.IndexOf("```", search, StringComparison.Ordinal);
            if (fence < 0) break;
            int bodyStart = text.IndexOf('\n', fence + 3);
            if (bodyStart < 0) break;
            int fenceEnd = text.IndexOf("```", bodyStart + 1, StringComparison.Ordinal);
            if (fenceEnd < 0) break;
            var block = text[(bodyStart + 1)..fenceEnd];
            int brace = block.IndexOf('{');
            if (brace >= 0)
            {
                int end = FindJsonValueEnd(block, brace);
                if (end > brace) yield return block[brace..end];
            }
            search = fenceEnd + 3;
        }

        // Then every balanced object in the text. Bounded so a long prose
        // response cannot make recovery quadratic.
        int seen = 0;
        for (int i = 0; i < text.Length && seen < 8; i++)
        {
            if (text[i] != '{') continue;
            int end = FindJsonValueEnd(text, i);
            if (end <= i) continue;
            yield return text[i..end];
            seen++;
            i = end - 1;
        }
    }

    /// <summary>
    /// Parses a JSON object without requiring the tool-call envelope. Used only
    /// by recovery, which normalizes the envelope afterwards.
    /// </summary>
    private static bool TryParseLooseJsonObject(string text, out JsonObject? parsed)
    {
        parsed = null;
        string repaired = RegexGenerated.TrailingCommasBeforeClosingBracketOrBrace.Replace(text, "$1");
        int openBrace = repaired.Count(c => c == '{');
        int closeBrace = repaired.Count(c => c == '}');
        if (closeBrace < openBrace)
            repaired += new string('}', openBrace - closeBrace);
        try
        {
            parsed = JsonNode.Parse(repaired) as JsonObject;
            return parsed is not null;
        }
        catch (JsonException)
        {
            return false;
        }
    }

    private bool TryNormalizeRecoveredCall(JsonObject source, out JsonObject? call)
    {
        call = null;
        var obj = source;

        // OpenAI-style {"type":"function","function":{...}} envelope.
        if (obj["function"] is JsonObject function)
        {
            var functionArgs = ReadRecoveredArguments(function);
            var functionName = ReadRecoveredString(function["name"]);
            if (TryBuildRecoveredCall(functionName, functionArgs, out call))
                return true;
        }

        // A wrapper such as {"tool_call": {...}}.
        if (obj["tool_call"] is JsonObject nested)
            obj = nested;
        else if (obj["call"] is JsonObject callNode)
            obj = callNode;

        var name = ReadRecoveredString(obj["tool"])
            ?? ReadRecoveredString(obj["name"])
            ?? ReadRecoveredString(obj["tool_name"])
            ?? ReadRecoveredString(obj["function_name"]);

        var args = ReadRecoveredArguments(obj);
        return TryBuildRecoveredCall(name, args, out call);
    }

    private JsonObject? ReadRecoveredArguments(JsonObject obj)
    {
        var node = obj["arguments"] ?? obj["args"] ?? obj["parameters"];
        if (node is JsonObject args) return args;

        if (node is JsonValue value && value.TryGetValue<string>(out var raw))
        {
            var trimmed = raw.Trim();
            if (trimmed.Length == 0) return null;
            if (TryParseLooseJsonObject(trimmed, out var parsed) && parsed is not null)
                return parsed;
        }

        // Some models put the arguments directly on the call object.
        var extras = new JsonObject();
        foreach (var kv in obj)
        {
            if (IsRecoveredEnvelopeKey(kv.Key)) continue;
            extras[kv.Key] = kv.Value?.DeepClone();
        }
        return extras.Count > 0 ? extras : null;
    }

    private static bool IsRecoveredEnvelopeKey(string key)
        => key is "tool" or "name" or "tool_name" or "function_name" or "function"
            or "arguments" or "args" or "parameters" or "type" or "id";

    private bool TryBuildRecoveredCall(string? name, JsonObject? args, out JsonObject? call)
    {
        call = null;
        if (args is null) return false;

        var resolved = ResolveRecoveredToolName(name, args);
        if (resolved is null) return false;

        call = new JsonObject
        {
            ["tool"] = resolved,
            ["arguments"] = args.DeepClone()
        };
        return true;
    }

    private string? ResolveRecoveredToolName(string? name, JsonObject args)
    {
        var names = _agentBuilder!.RegisteredToolNames;

        if (!string.IsNullOrWhiteSpace(name))
        {
            var resolved = ResolveRegisteredName(names, name);
            if (resolved is not null) return resolved;

            if (ToolCallRecovery == ToolCallRecoveryMode.Loose)
            {
                var fuzzy = ResolveFuzzyToolName(names, name, args);
                if (fuzzy is not null) return fuzzy;
            }
        }

        return InferToolFromArguments(args);
    }

    /// <summary>
    /// Exact, then case-insensitive, then separator-insensitive. Each stage
    /// stops at a unique match; two candidates at the same stage are ambiguous
    /// and stay unresolved rather than the first one being picked.
    /// </summary>
    private static string? ResolveRegisteredName(IReadOnlyList<string> names, string requested)
    {
        var exact = names.Where(n => string.Equals(n, requested, StringComparison.Ordinal)).ToList();
        if (exact.Count == 1) return exact[0];
        if (exact.Count > 1) return null;

        var insensitive = names.Where(n => string.Equals(n, requested, StringComparison.OrdinalIgnoreCase)).ToList();
        if (insensitive.Count == 1) return insensitive[0];
        if (insensitive.Count > 1) return null;

        var normalized = ToolIdentifier.Normalize(requested);
        if (normalized.Length == 0) return null;
        var alias = names.Where(n => ToolIdentifier.Normalize(n) == normalized).ToList();
        return alias.Count == 1 ? alias[0] : null;
    }

    /// <summary>
    /// Loose-only: the unique closest registered name within the typo
    /// threshold, provided the call's arguments fit that tool and do not point
    /// at a filesystem location.
    /// </summary>
    private string? ResolveFuzzyToolName(IReadOnlyList<string> names, string requested, JsonObject args)
    {
        if (ContainsPathLikeArgument(args)) return null;

        var normalized = ToolIdentifier.Normalize(requested);
        if (normalized.Length < 4) return null;

        var scored = new List<(string Name, int Distance)>();
        foreach (var candidate in names)
        {
            var candidateNormalized = ToolIdentifier.Normalize(candidate);
            int distance = ToolIdentifier.Distance(normalized, candidateNormalized);
            if (!ToolIdentifier.IsWithinFuzzyThreshold(normalized, candidateNormalized, distance))
                continue;
            scored.Add((candidate, distance));
        }

        if (scored.Count == 0) return null;
        int best = scored.Min(x => x.Distance);
        var winners = scored.Where(x => x.Distance == best).Select(x => x.Name).ToList();
        if (winners.Count != 1) return null;

        var winner = winners[0];
        if (!RequiredArgumentsFit(winner, args)) return null;
        if (CandidateTakesPathArgument(winner, args)) return null;
        return winner;
    }

    /// <summary>
    /// Infers a tool only when the argument shape identifies exactly one
    /// registered tool. The choice payload is checked first: the historical
    /// <c>present_choices</c> spelling is preferred, then any other registered
    /// choice-like name or a schema that declares a <c>choices</c> property.
    /// </summary>
    private string? InferToolFromArguments(JsonObject args)
    {
        var tools = RegisteredToolDescriptors();
        if (tools.Count == 0) return null;

        // Inference is a guess, and in Loose a guess must never be aimed at a file.
        if (ToolCallRecovery == ToolCallRecoveryMode.Loose && ContainsPathLikeArgument(args))
            return null;

        var keys = args
            .Select(kv => ToolIdentifier.Normalize(kv.Key))
            .Where(key => key.Length > 0)
            .ToHashSet(StringComparer.Ordinal);

        if (ChoicePayloadKeys.Any(keys.Contains))
        {
            var present = tools
                .Where(t => t.NormalizedName == "presentchoices")
                .Select(t => t.Name)
                .Distinct(StringComparer.Ordinal)
                .ToList();
            if (present.Count == 1) return present[0];
            if (present.Count > 1) return null;

            var choiceLike = tools
                .Where(t => t.DeclaresChoices
                    || t.NormalizedName.Contains("choice", StringComparison.Ordinal))
                .Select(t => t.Name)
                .Distinct(StringComparer.Ordinal)
                .ToList();
            if (choiceLike.Count == 1) return choiceLike[0];
            if (choiceLike.Count > 1) return null;
        }

        var matches = new List<string>();
        foreach (var tool in tools)
        {
            if (tool.Required.Count == 0) continue;
            if (tool.Required.All(required =>
                    keys.Contains(required) || KeyFuzzilyMatches(args, required)))
            {
                matches.Add(tool.Name);
            }
        }

        var distinct = matches.Distinct(StringComparer.Ordinal).ToList();
        return distinct.Count == 1 ? distinct[0] : null;
    }

    private static readonly string[] ChoicePayloadKeys =
        ["choices", "options", "ids", "labels", "actiontypes"];

    private readonly record struct ToolDescriptor(
        string Name,
        string NormalizedName,
        IReadOnlySet<string> Required,
        bool DeclaresChoices);

    private List<ToolDescriptor> RegisteredToolDescriptors()
    {
        var descriptors = new List<ToolDescriptor>();
        var registered = _agentBuilder!.RegisteredToolNames.ToHashSet(StringComparer.Ordinal);

        foreach (var definition in _agentBuilder.ToolDefinitions.OfType<JsonObject>())
        {
            var name = definition["name"]?.GetValue<string>();
            if (string.IsNullOrWhiteSpace(name) || !registered.Contains(name)) continue;

            var required = new HashSet<string>(StringComparer.Ordinal);
            if (definition["parameters"]?["required"] is JsonArray requiredArray)
            {
                foreach (var item in requiredArray)
                    if (item?.GetValue<string>() is { Length: > 0 } key)
                        required.Add(ToolIdentifier.Normalize(key));
            }

            bool declaresChoices = definition["parameters"]?["properties"] is JsonObject properties
                && properties.Any(p => ToolIdentifier.Normalize(p.Key) == "choices");

            descriptors.Add(new ToolDescriptor(
                name,
                ToolIdentifier.Normalize(name),
                required,
                declaresChoices));
        }

        return descriptors;
    }

    private bool KeyFuzzilyMatches(JsonObject args, string required)
    {
        if (ToolCallRecovery != ToolCallRecoveryMode.Loose) return false;

        bool matched = false;
        foreach (var kv in args)
        {
            var key = ToolIdentifier.Normalize(kv.Key);
            int distance = ToolIdentifier.Distance(required, key);
            if (!ToolIdentifier.IsWithinFuzzyThreshold(required, key, distance)) continue;
            if (matched) return false;      // two keys are equally plausible
            matched = true;
        }
        return matched;
    }

    private static bool ContainsPathLikeArgument(JsonObject args)
        => ToolIdentifier.ContainsPathLikeArgument(args);

    /// <summary>
    /// True when the call supplies a non-empty value to a parameter whose name
    /// marks it as a filesystem location (path, file, directory). The value
    /// check catches bare filenames that <see cref="ToolIdentifier.LooksLikePath"/>
    /// cannot identify without the schema.
    /// </summary>
    private bool CandidateTakesPathArgument(string toolName, JsonObject args)
    {
        var definition = FindToolDefinition(toolName);
        if (definition is null) return false;

        var declared = DeclaredArgumentNames(definition);
        foreach (var kv in args)
        {
            if (kv.Value is not JsonValue value
                || !value.TryGetValue<string>(out var text)
                || text.Length == 0)
            {
                continue;
            }

            var matched = MatchArgumentName(kv.Key, declared, allowFuzzy: true);
            if (matched is not null && ToolIdentifier.IsPathLikeKey(matched))
                return true;
        }
        return false;
    }

    private bool RequiredArgumentsFit(string toolName, JsonObject args)
    {
        var definition = FindToolDefinition(toolName);
        if (definition is null || definition["parameters"]?["required"] is not JsonArray required)
            return true;

        var suppliedKeys = args.Select(kv => kv.Key).ToList();
        bool allowFuzzy = ToolCallRecovery == ToolCallRecoveryMode.Loose;
        foreach (var item in required)
        {
            if (item?.GetValue<string>() is not { Length: > 0 } key) continue;
            if (MatchArgumentName(key, suppliedKeys, allowFuzzy) is null)
                return false;
        }
        return true;
    }

    /// <summary>
    /// Resolves one supplied argument key to a declared name. Exact,
    /// case-insensitive and separator-insensitive matches are always used;
    /// fuzzy matching runs only when <paramref name="allowFuzzy"/> is set and a
    /// single candidate is within the typo threshold.
    /// </summary>
    private static string? MatchArgumentName(string provided, IReadOnlyList<string> declared, bool allowFuzzy)
    {
        if (declared.Count == 0) return null;

        var exact = declared.Where(d => string.Equals(d, provided, StringComparison.Ordinal)).ToList();
        if (exact.Count == 1) return exact[0];
        if (exact.Count > 1) return null;

        var insensitive = declared.Where(d => string.Equals(d, provided, StringComparison.OrdinalIgnoreCase)).ToList();
        if (insensitive.Count == 1) return insensitive[0];
        if (insensitive.Count > 1) return null;

        var normalized = ToolIdentifier.Normalize(provided);
        if (normalized.Length == 0) return null;
        var alias = declared.Where(d => ToolIdentifier.Normalize(d) == normalized).ToList();
        if (alias.Count == 1) return alias[0];
        if (alias.Count > 1) return null;

        if (!allowFuzzy) return null;

        var scored = new List<(string Name, int Distance)>();
        foreach (var candidate in declared)
        {
            var candidateNormalized = ToolIdentifier.Normalize(candidate);
            int distance = ToolIdentifier.Distance(normalized, candidateNormalized);
            if (!ToolIdentifier.IsWithinFuzzyThreshold(normalized, candidateNormalized, distance))
                continue;
            scored.Add((candidate, distance));
        }

        if (scored.Count == 0) return null;
        int best = scored.Min(x => x.Distance);
        var winners = scored.Where(x => x.Distance == best).Select(x => x.Name).ToList();
        return winners.Count == 1 ? winners[0] : null;
    }

    private static List<string> DeclaredArgumentNames(JsonObject definition)
    {
        var names = new List<string>();
        if (definition["parameters"]?["properties"] is JsonObject properties)
        {
            foreach (var kv in properties)
                if (kv.Key.Length > 0)
                    names.Add(kv.Key);
        }
        return names;
    }

    private JsonObject? FindToolDefinition(string toolName)
        => _agentBuilder?.ToolDefinitions
            .OfType<JsonObject>()
            .FirstOrDefault(t => string.Equals(
                t["name"]?.GetValue<string>(), toolName, StringComparison.Ordinal));

    /// <summary>
    /// Rewrites argument keys to the names the tool declares. Case and
    /// separator differences are always normalized; near-miss spelling is
    /// repaired only under <see cref="ToolCallRecoveryMode.Loose"/>. A key is
    /// never overwritten, and an ambiguous match is left as the model wrote it.
    /// </summary>
    private JsonObject CanonicalizeArguments(JsonObject call)
    {
        if (call["tool"]?.GetValue<string>() is not { Length: > 0 } toolName) return call;
        if (!IsRegisteredToolName(toolName)) return call;
        if (call["arguments"] is not JsonObject args) return call;

        var definition = FindToolDefinition(toolName);
        if (definition is null) return call;

        var declared = DeclaredArgumentNames(definition);
        if (declared.Count == 0) return call;

        bool allowFuzzy = ToolCallRecovery == ToolCallRecoveryMode.Loose;
        var canonical = new JsonObject();
        foreach (var kv in args)
        {
            var target = MatchArgumentName(kv.Key, declared, allowFuzzy);
            var key = target ?? kv.Key;

            // Never overwrite a value the model already supplied under the
            // canonical key; keep the original spelling so no argument is lost.
            if (!string.Equals(key, kv.Key, StringComparison.Ordinal)
                && (args.ContainsKey(key) || canonical.ContainsKey(key)))
            {
                key = kv.Key;
            }

            if (!canonical.ContainsKey(key))
                canonical[key] = kv.Value?.DeepClone();
            else
                canonical[kv.Key] = kv.Value?.DeepClone();
        }

        call["arguments"] = canonical;
        return call;
    }

    private static string? ReadRecoveredString(JsonNode? node)
        => node is JsonValue value && value.TryGetValue<string>(out var text)
            && !string.IsNullOrWhiteSpace(text)
            ? text
            : null;

    /// <summary>
    /// Parses <c>&lt;tool_call&gt;&lt;function=NAME&gt;&lt;parameter=KEY&gt;value&lt;/parameter&gt;...&lt;/function&gt;&lt;/tool_call&gt;</c>.
    /// Tolerates a missing <c>&lt;/function&gt;</c> or <c>&lt;/tool_call&gt;</c> and
    /// a truncated final parameter, matching the repair the JSON formats get.
    /// Every argument value is returned as a string.
    /// </summary>
    private static bool TryParseXmlFunctionCall(string text, out JsonObject? parsed)
    {
        parsed = null;
        const string fnOpen = "<function=", paramOpen = "<parameter=", paramClose = "</parameter>";

        int fn = text.IndexOf(fnOpen, StringComparison.Ordinal);
        if (fn < 0) return false;
        int nameStart = fn + fnOpen.Length;
        int nameEnd = text.IndexOf('>', nameStart);
        if (nameEnd < 0) return false;
        string name = text[nameStart..nameEnd].Trim();
        if (name.Length == 0) return false;

        int bodyEnd = text.IndexOf("</function>", nameEnd, StringComparison.Ordinal);
        if (bodyEnd < 0) bodyEnd = text.IndexOf("</tool_call>", nameEnd, StringComparison.Ordinal);
        if (bodyEnd < 0) bodyEnd = text.Length;

        var args = new JsonObject();
        int pos = nameEnd + 1;
        while (pos < bodyEnd)
        {
            int p = text.IndexOf(paramOpen, pos, StringComparison.Ordinal);
            if (p < 0 || p >= bodyEnd) break;
            int keyStart = p + paramOpen.Length;
            int keyEnd = text.IndexOf('>', keyStart);
            if (keyEnd < 0 || keyEnd > bodyEnd) break;
            string key = text[keyStart..keyEnd].Trim();

            int valStart = keyEnd + 1;
            int valEnd = text.IndexOf(paramClose, valStart, StringComparison.Ordinal);
            bool closed = valEnd >= 0 && valEnd <= bodyEnd;
            if (!closed) valEnd = bodyEnd;

            if (key.Length > 0)
                args[key] = text[valStart..valEnd].Trim('\r', '\n');

            pos = closed ? valEnd + paramClose.Length : bodyEnd;
        }

        parsed = new JsonObject { ["tool"] = name, ["arguments"] = args };
        return true;
    }

    /// <summary>
    /// Converts an XML call's string arguments to the schema's declared types:
    /// integer, number and boolean are parsed; array and object must be JSON;
    /// anything unparseable, or with no declared type, stays a string.
    /// </summary>
    private JsonObject CoerceXmlCall(JsonObject call)
    {
        string name = call["tool"]!.GetValue<string>();
        JsonObject? props = _agentBuilder?.ToolDefinitions
            .OfType<JsonObject>()
            .FirstOrDefault(t => t["name"]?.GetValue<string>() == name)?["parameters"]?["properties"] as JsonObject;

        var result = new JsonObject();
        foreach (var kv in call["arguments"]!.AsObject())
        {
            string raw = kv.Value?.GetValue<string>() ?? "";
            var property = MatchProperty(props, kv.Key);
            string? type = (property as JsonObject)?["type"]?.GetValue<string>();
            result[kv.Key] = CoerceXmlValue(raw, type);
        }
        return new JsonObject { ["tool"] = name, ["arguments"] = result };
    }

    /// <summary>
    /// The declared property for an XML parameter key: exact, then
    /// case-insensitive, then separator-insensitive when unique.
    /// </summary>
    private static JsonNode? MatchProperty(JsonObject? props, string key)
    {
        if (props is null) return null;
        if (props[key] is { } exact) return exact;

        foreach (var kv in props)
            if (string.Equals(kv.Key, key, StringComparison.OrdinalIgnoreCase))
                return kv.Value;

        var normalized = ToolIdentifier.Normalize(key);
        JsonNode? found = null;
        foreach (var kv in props)
        {
            if (ToolIdentifier.Normalize(kv.Key) != normalized) continue;
            if (found is not null) return null;     // ambiguous
            found = kv.Value;
        }
        return found;
    }

    private static JsonNode CoerceXmlValue(string raw, string? type)
    {
        string t = raw.Trim();
        switch (type)
        {
            case "integer" when long.TryParse(t, System.Globalization.NumberStyles.Integer,
                                              System.Globalization.CultureInfo.InvariantCulture, out long l):
                return JsonValue.Create(l)!;
            case "number" when double.TryParse(t, System.Globalization.NumberStyles.Float,
                                               System.Globalization.CultureInfo.InvariantCulture, out double d):
                return JsonValue.Create(d)!;
            case "boolean" when bool.TryParse(t, out bool b):
                return JsonValue.Create(b)!;
            case "array" or "object":
                try
                {
                    var node = JsonNode.Parse(t);
                    if (node is JsonArray or JsonObject) return node!;
                }
                catch (JsonException) { }
                break;
        }
        return JsonValue.Create(raw)!;
    }

    /// <summary>
    /// Returns true when <paramref name="text"/> contains a valid agent tool-call
    /// JSON object, i.e. has both a <c>tool</c> string field and an
    /// <c>arguments</c> object field. Accepts two formats:
    /// <list type="bullet">
    ///   <item><c>&lt;tool_call&gt;{"tool":"name","arguments":{...}}&lt;/tool_call&gt;</c></item>
    ///   <item><c>{"tool":"name","arguments":{...}}</c> — raw JSON</item>
    /// </list>
    /// Performs light repair on common model-output malformations (trailing
    /// commas, truncated brackets) before attempting to parse. Sets
    /// <paramref name="parsed"/> on success.
    /// </summary>
    private static bool TryParseToolCall(string text, ToolCallFormat format, out JsonObject? parsed)
    {
        parsed = null;
        if (format == ToolCallFormat.None) return false;
        var trimmed = text.Trim();
        if (trimmed.Length == 0) return false;

        // Qwen3.5's XML contract. Arguments stay strings here; TryParseCall
        // converts them to the types the tool's schema declares.
        if (format == ToolCallFormat.QwenXml)
            return TryParseXmlFunctionCall(trimmed, out parsed);

        // Qwen-instruct's native contract: a raw {"name":...,"arguments":...}
        // object with no wrapper. Look there first; tolerates the tagged wrapper
        // for a model that half-remembers the SharpMind shape.
        if (format == ToolCallFormat.Qwen)
        {
            if (trimmed[0] == '{')
            {
                int valueEnd = FindJsonValueEnd(trimmed, 0);
                if (valueEnd >= 0 && TryParseJsonObject(trimmed[..valueEnd], out parsed)) return true;
                // Cut off mid-generation (no closing brace) — the repair logic
                // in TryParseJsonObject finishes it.
                if (TryParseJsonObject(trimmed, out parsed)) return true;
            }
            if (TryParseTaggedBlock(trimmed, out parsed)) return true;
            return TryParseSloppyBlock(trimmed, out parsed);
        }

        // Mistral's native contract: [TOOL_CALLS]{"name":...,"arguments":...}
        if (format == ToolCallFormat.Mistral)
        {
            int marker = trimmed.IndexOf("[TOOL_CALLS]", StringComparison.Ordinal);
            if (marker >= 0)
            {
                int jsonStart = marker + "[TOOL_CALLS]".Length;
                while (jsonStart < trimmed.Length && char.IsWhiteSpace(trimmed[jsonStart]))
                    jsonStart++;
                if (jsonStart < trimmed.Length && trimmed[jsonStart] == '{')
                {
                    int valueEnd = FindJsonValueEnd(trimmed, jsonStart);
                    if (valueEnd >= 0 && TryParseJsonObject(trimmed[jsonStart..valueEnd], out parsed)) return true;
                    if (TryParseJsonObject(trimmed[jsonStart..], out parsed)) return true;
                }
            }
            // Tolerate a raw JSON object with no marker.
            if (trimmed[0] == '{')
            {
                int valueEnd = FindJsonValueEnd(trimmed, 0);
                if (valueEnd >= 0 && TryParseJsonObject(trimmed[..valueEnd], out parsed)) return true;
                if (TryParseJsonObject(trimmed, out parsed)) return true;
            }
            return false;
        }

        // Llama-3's native contract: a raw JSON object (often preceded by
        // <|python_tag|> but that token is stripped from the visible stream).
        // Tolerates the pipe-less <python_tag> variant a model may drift to.
        if (format == ToolCallFormat.Llama3)
        {
            int marker = trimmed.IndexOf("<|python_tag|>", StringComparison.Ordinal);
            if (marker < 0) marker = trimmed.IndexOf("<python_tag>", StringComparison.Ordinal);
            int markerLen = marker >= 0
                ? (trimmed.AsSpan(marker).StartsWith("<|python_tag|>") ? "<|python_tag|>".Length : "<python_tag>".Length)
                : 0;
            int start = marker >= 0 ? marker + markerLen : 0;
            while (start < trimmed.Length && char.IsWhiteSpace(trimmed[start]))
                start++;
            if (start < trimmed.Length && trimmed[start] == '{')
            {
                int valueEnd = FindJsonValueEnd(trimmed, start);
                if (valueEnd >= 0 && TryParseJsonObject(trimmed[start..valueEnd], out parsed)) return true;
                if (TryParseJsonObject(trimmed[start..], out parsed)) return true;
            }
            if (trimmed[0] == '{' && start != 0)
            {
                int valueEnd = FindJsonValueEnd(trimmed, 0);
                if (valueEnd >= 0 && TryParseJsonObject(trimmed[..valueEnd], out parsed)) return true;
                if (TryParseJsonObject(trimmed, out parsed)) return true;
            }
            // Tolerate a <tool_call> wrapper if the model drifts.
            if (TryParseTaggedBlock(trimmed, out parsed)) return true;
            return false;
        }

        // Gemma/functiongemma's native contract: a {"name":...,"args":...}
        // JSON object, optionally wrapped in <function_call> tags, or preceded
        // by a "functionCall" marker.
        if (format == ToolCallFormat.Gemma)
        {
            // <function_call>{...}</function_call> wrapper
            int fcStart = trimmed.IndexOf("<function_call>", StringComparison.Ordinal);
            if (fcStart >= 0)
            {
                int jsonStart = fcStart + "<function_call>".Length;
                while (jsonStart < trimmed.Length && char.IsWhiteSpace(trimmed[jsonStart]))
                    jsonStart++;
                int fcEnd = trimmed.IndexOf("</function_call>", StringComparison.Ordinal);
                int end = fcEnd >= 0 ? fcEnd : trimmed.Length;
                if (jsonStart < end && jsonStart < trimmed.Length && trimmed[jsonStart] == '{')
                    if (TryParseJsonObject(trimmed[jsonStart..end], out parsed)) return true;
            }
            // "functionCall" prefix marker (Gemini-style output)
            int fname = trimmed.IndexOf("functionCall", StringComparison.Ordinal);
            if (fname >= 0)
            {
                int jsonStart = trimmed.IndexOf('{', fname);
                if (jsonStart >= 0)
                {
                    int valueEnd = FindJsonValueEnd(trimmed, jsonStart);
                    if (valueEnd >= 0 && TryParseJsonObject(trimmed[jsonStart..valueEnd], out parsed)) return true;
                    if (TryParseJsonObject(trimmed[jsonStart..], out parsed)) return true;
                }
            }
            // Raw JSON object with "args" key
            if (trimmed[0] == '{')
            {
                int valueEnd = FindJsonValueEnd(trimmed, 0);
                if (valueEnd >= 0 && TryParseJsonObject(trimmed[..valueEnd], out parsed)) return true;
                if (TryParseJsonObject(trimmed, out parsed)) return true;
            }
            return false;
        }

        // SharpMind: the tagged contract first, then the sloppy
        // "<tool_call {json}" a small model drifts to, then a raw JSON object.
        if (TryParseTaggedBlock(trimmed, out parsed)) return true;
        if (TryParseSloppyBlock(trimmed, out parsed)) return true;
        if (trimmed[0] == '{') return TryParseJsonObject(trimmed, out parsed);
        return false;
    }

    private static bool TryParseTaggedBlock(string trimmed, out JsonObject? parsed)
    {
        parsed = null;
        var toolCallM = RegexGenerated.ToolCallBlocks.Match(trimmed);// Regex.Match(trimmed, @"<tool_call>(.*?)</tool_call>", RegexOptions.Singleline);
        if (!toolCallM.Success) return false;
        string inner = toolCallM.Groups[1].Value.Trim();
        return TryParseJsonObject(inner, out parsed);
    }

    private static bool TryParseSloppyBlock(string trimmed, out JsonObject? parsed)
    {
        parsed = null;
        // A model that starts a call as "<tool_call {json}" and never emits the
        // '>' or the closing tag. The first parseable tool-call JSON after the
        // <tool_call marker is the call; a narration prefix is fine.
        int marker = trimmed.IndexOf("<tool_call", StringComparison.Ordinal);
        if (marker < 0) return false;
        int jsonStart = marker + "<tool_call".Length;
        while (jsonStart < trimmed.Length && (char.IsWhiteSpace(trimmed[jsonStart]) || trimmed[jsonStart] == '>'))
            jsonStart++;
        if (jsonStart >= trimmed.Length || trimmed[jsonStart] != '{') return false;
        int valueEnd = FindJsonValueEnd(trimmed, jsonStart);
        if (valueEnd >= 0 && TryParseJsonObject(trimmed[jsonStart..valueEnd], out parsed)) return true;
        // The JSON was cut off mid-generation (no closing brace) — let
        // TryParseJsonObject's truncation repair finish it.
        return TryParseJsonObject(trimmed[jsonStart..], out parsed);
    }

    /// <summary>
    /// Strips model output that is tool machinery rather than prose:
    /// complete <c>&lt;tool_call&gt;</c> blocks (parsed above, or too malformed
    /// to parse) and a trailing unclosed <c>&lt;tool_call&gt;</c> span. Also
    /// strips the leading markers of native-function-calling models
    /// (<c>[TOOL_CALLS]</c>, <c>&lt;|python_tag|&gt;</c>,
    /// <c>&lt;function_call&gt;</c>) so their machinery cannot leak into the
    /// transcript as ordinary text.
    /// </summary>
    private static string SanitizeToolMarkup(string text)
    {
        string result = text;

        // Remove complete <tool_call>...</tool_call> blocks
        int tcIdx = result.IndexOf("<tool_call", StringComparison.Ordinal);
        if (tcIdx >= 0)
        {
            string stripped = RegexGenerated.ToolCallBlocks.Replace(result, string.Empty);
            int open = stripped.IndexOf("<tool_call", StringComparison.Ordinal);
            result = open < 0 ? stripped : stripped[..open];
        }

        // Remove complete <function_call>...</function_call> blocks
        int fcOpen = result.IndexOf("<function_call>", StringComparison.Ordinal);
        if (fcOpen >= 0)
        {
            result = RegexGenerated.FunctionBlocks.Replace(result, string.Empty);  //Regex.Replace( result, "<function_call>.*?</function_call>", string.Empty, System.Text.RegularExpressions.RegexOptions.Singleline);
            // Drop a trailing unclosed <function_call span
            int fcRemaining = result.IndexOf("<function_call", StringComparison.Ordinal);
            if (fcRemaining >= 0)
                result = result[..fcRemaining];
        }

        // Remove [TOOL_CALLS] marker (Mistral)
        result = result.Replace("[TOOL_CALLS]", string.Empty);

        // Remove <|python_tag|> marker (Llama-3) — and the pipe-less
        // <python_tag> variant a model may drift to.
        result = result.Replace("<|python_tag|>", string.Empty);
        result = result.Replace("<python_tag>", string.Empty);

        // Remove a leading "functionCall" marker (Gemma/Gemini-style)
        int fcMarker = result.IndexOf("functionCall", StringComparison.Ordinal);
        if (fcMarker >= 0 && fcMarker <= 1)
            result = result[(fcMarker + "functionCall".Length)..];

        return result;
    }

    /// <summary>
    /// True when the whole trimmed response is a JSON envelope in the agent's
    /// "Final Response Format" (<c>{ "status": "success"|"error", "data"|
    /// "message": ... }</c>) instead of an actual reply. A model that is still
    /// learning the tool contract emits this envelope rather than
    /// <c>&lt;tool_call&gt;</c> markup; showing it as prose just dumps JSON on
    /// the user. Only fires when there is no wrapper text at all, so a genuine
    /// answer that happens to quote one is untouched.
    /// </summary>
    private static bool IsFabricatedToolResultJson(string text)
    {
        string trimmed = text.Trim();
        if (trimmed.Length == 0 || trimmed[0] != '{') return false;
        try
        {
            if (JsonNode.Parse(trimmed) is not JsonObject obj) return false;
            if (obj["status"]?.GetValueKind() != JsonValueKind.String) return false;
            string status = obj["status"]!.GetValue<string>();
            return status is "success" or "error"
                && (obj.ContainsKey("data") || obj.ContainsKey("message"));
        }
        catch (JsonException)
        {
            return false;
        }
    }

    /// <summary>
    /// True while streamed text begins with "[" and could still become, or already is, a
    /// fabricated tool-result header. Such text is held rather than shown. Plain bracketed
    /// prose is held only until its closing bracket and then released, at the end of the turn.
    /// </summary>
    private bool HoldsToolResultHeader(string visible)
    {
        string trimmed = visible.TrimStart();
        if (!trimmed.StartsWith('[')) return false;
        if (trimmed.IndexOf(']') < 0) return true;
        return IsFabricatedToolResultText(trimmed);
    }

    /// <summary>
    /// True when the response opens with a tool-result header, such as
    /// <c>[GetWeather city=Paris] 21C</c> or <c>[Measure] ok</c>, for a registered tool. Only
    /// the runtime writes these headers; a model that writes one has invented the result
    /// instead of calling the tool.
    /// </summary>
    private bool IsFabricatedToolResultText(string text)
    {
        if (_agentBuilder is null) return false;
        string trimmed = text.TrimStart();
        if (!trimmed.StartsWith('[')) return false;
        int close = trimmed.IndexOf(']');
        if (close < 2) return false;

        // The header is "[Name" optionally followed by " key=value" pairs, then "]".
        string head = trimmed[1..close];
        string name = head.Split(' ', 2)[0];
        return _agentBuilder.RegisteredToolNames.Any(t => string.Equals(t, name, StringComparison.Ordinal));
    }

    /// <summary>
    /// True when the response begins with a JSON object shaped like a tool call
    /// (<c>arguments</c> plus a <c>name</c>/<c>tool</c> key) that did not parse
    /// as one — truncated or malformed call machinery a small model emits when
    /// it runs out of attention (e.g. <c>{"name":"UIGetFreeMemory","arguments":{"}}</c>).
    /// Such output is neither a call to dispatch nor prose worth showing or
    /// persisting: drop it from both the stream and the history.
    /// </summary>
    private static bool LooksLikeFailedToolAttempt(string text)
    {
        if (string.IsNullOrWhiteSpace(text)) return false;
        int start = 0;
        while (start < text.Length && char.IsWhiteSpace(text[start])) start++;
        if (start >= text.Length || text[start] != '{') return false;
        string lower = text.ToLowerInvariant();
        return lower.Contains("\"arguments\"", StringComparison.Ordinal)
            && (lower.Contains("\"name\"", StringComparison.Ordinal)
                || lower.Contains("\"tool\"", StringComparison.Ordinal));
    }

    /// <summary>
    /// Returns the index just past the outermost JSON value that starts at
    /// <paramref name="start"/> (which must be <c>{</c> or <c>[</c>), honouring
    /// strings and escapes, or -1 when the value is not yet complete. Used to
    /// decide at stream time whether the response is still a pure JSON envelope
    /// that should be held back.
    /// </summary>
    private static int FindJsonValueEnd(string s, int start)
    {
        char open = s[start];
        char close = open == '{' ? '}' : open == '[' ? ']' : '\0';
        if (close == '\0') return -1;
        bool inString = false, escaped = false;
        int depth = 0;
        for (int i = start; i < s.Length; i++)
        {
            char c = s[i];
            if (inString)
            {
                if (escaped) { escaped = false; continue; }
                if (c == '\\') { escaped = true; continue; }
                if (c == '"') inString = false;
                continue;
            }
            if (c == '"') { inString = true; continue; }
            if (c == open) depth++;
            else if (c == close) { depth--; if (depth == 0) return i + 1; }
        }
        return -1;
    }

    /// <summary>
    /// Attempts to parse <paramref name="text"/> as a tool-call JSON object
    /// (with light repair: trailing comma removal, bracket truncation fixup).
    /// Returns true when the result is a <see cref="JsonObject"/> containing
    /// both a tool name and an <c>arguments</c> object. Accepts SharpMind's
    /// <c>tool</c> field or Qwen-instruct's native <c>name</c> field; the
    /// latter is normalized into <c>tool</c> so downstream code only reads one
    /// key.
    /// </summary>
    private static bool TryParseJsonObject(string text, out JsonObject? parsed)
    {
        parsed = null;

        // Light repair: remove trailing commas before ] or }
        string repaired = RegexGenerated.TrailingCommasBeforeClosingBracketOrBrace.Replace(text,"$1");// Regex.Replace(text, @",\s*([}\]])", "$1");

        // If the text ends without a closing brace and has an odd count of
        // opening vs closing braces, append the missing closing brace.
        int openBrace = repaired.Count(c => c == '{');
        int closeBrace = repaired.Count(c => c == '}');
        if (closeBrace < openBrace)
            repaired += new string('}', openBrace - closeBrace);

        try
        {
            var node = JsonNode.Parse(repaired);
            if (node is not JsonObject obj) return false;
            var nameNode = obj["tool"] ?? obj["name"];
            if (nameNode?.GetValueKind() != JsonValueKind.String) return false;
            if (obj["arguments"] is not JsonObject && obj["args"] is not JsonObject) return false;
            // Normalize the Qwen-native {"name": ...} shape so the rest of the
            // pipeline (dispatch, the ProcessToolRequest seam, the ToolCall
            // entry) always reads obj["tool"]. Remove "name" first — the node
            // still has "name" as its parent, so it cannot be re-attached under
            // "tool" while it sits there.
            if (obj["tool"] is null && obj["name"] is { } nameValue)
            {
                obj.Remove("name");
                obj["tool"] = nameValue;
            }
            // Normalize Gemma's {"args": ...} key to "arguments" so the rest of
            // the pipeline (line: toolCall["arguments"]!.AsObject()) works
            // unchanged.
            if (obj["args"] is { } argsValue)
            {
                obj.Remove("args");
                obj["arguments"] = argsValue;
            }
            parsed = obj;
            return true;
        }
        catch (JsonException)
        {
            return false;
        }
    }

    /// <summary>
    /// Detects a failed native-JSON tool-call attempt: a complete JSON object
    /// with a top-level string "name" (or "tool") but no "arguments"/"args"
    /// block. Small native-format models (Qwen/Mistral/Llama3/Gemma) emit this
    /// when they reach for a tool but drop the arguments envelope; it must be
    /// suppressed as tool machinery, not surfaced as a JSON prose answer.
    /// </summary>
    private static bool IsFailedNativeCallAttempt(string text)
    {
        if (string.IsNullOrWhiteSpace(text) || text[0] != '{')
            return false;
        try
        {
            if (JsonNode.Parse(text) is not JsonObject obj) return false;
            var nameNode = obj["name"] ?? obj["tool"];
            if (nameNode?.GetValueKind() != JsonValueKind.String) return false;
            if (obj["arguments"] is JsonObject || obj["args"] is JsonObject) return false;
            return true;
        }
        catch (JsonException)
        {
            return false;
        }
    }

    // Agent call tag parsing
    // Format: {{agent:<name>[:temp=<X>][:seed=<Y>]:<query>}}
    // Examples:
    //   {{agent:Athena-Alpha:research quantum computing}}
    //   {{agent:Hermes-Gamma:temp=0.7:seed=42:summarize this text}}

    private static bool TryParseAgentTag(string text, out string? name, out float? temperature, out int? seed, out string? query)
    {
        name = null; temperature = null; seed = null; query = null;
        var trimmed = text.Trim();
        if (!trimmed.StartsWith("{{agent:")) return false;
        if (!trimmed.EndsWith("}}")) return false;

        var inner = trimmed.AsSpan(8, trimmed.Length - 10); // strip "{{agent:" and "}}"

        int firstColon = inner.IndexOf(':');
        if (firstColon <= 0) return false;

        name = inner[..firstColon].ToString();

        // Parse optional params from middle segments; everything after params is the query
        int queryStart = firstColon + 1;
        while (queryStart < inner.Length)
        {
            int nextColon = inner[queryStart..].IndexOf(':');
            int segEnd = nextColon < 0 ? inner.Length : queryStart + nextColon;
            var segment = inner[queryStart..segEnd].ToString();

            if (segment.StartsWith("temp=") && float.TryParse(segment.AsSpan(5), out var t))
            {
                temperature = t;
                queryStart = segEnd + 1;
            }
            else if (segment.StartsWith("seed=") && int.TryParse(segment.AsSpan(5), out var s))
            {
                seed = s;
                queryStart = segEnd + 1;
            }
            else
            {
                query = inner[queryStart..].ToString();
                return true;
            }
        }

        // No query found
        return false;
    }

    private async Task<string> ExecuteSubAgentAsync(
        IAgent agent,
        string query,
        float? temperatureOverride,
        int? seedOverride,
        Action<string>? onSubFragment = null,
        CancellationToken ct = default)
    {
        // Build the sub-agent's prompt: system prompt + user query
        var prompt = $"{agent.Config.SystemPrompt}\n{query}";

        // Resolve temperature: override → agent config → tier default
        float temp = temperatureOverride ?? agent.Config.Temperature ?? 0.65f;
        int? seed = seedOverride ?? agent.Config.Seed;

        var sampleCfg = new SamplingConfig
        {
            Temperature = temp,
            TopK = TopK,
            TopP = TopP,
            Seed = seed,
        };

        var genCfg = new GenerationConfig
        {
            // A sub-agent answers one self-contained task: cap its reply at a
            // quarter of the parent's budget (never below 64 tokens) so it cannot
            // run to the full parent limit.
            MaxNewTokens = Math.Max(64, MaxNewTokens / 4),
            RepetitionPenalty = RepetitionPenalty,
            // Sub-agents run on the same conversation budget; leaving this at the
            // GenerationConfig default (0 = full context) makes each sub-agent
            // token rescan the whole prompt.
            RepetitionWindow = RepetitionWindow,
            StopTokenIds = StopTokenIds ?? _tokenizer.GetEndOfGenerationIds(),
            StopStrings = MergeStopStrings(_formatter?.DefaultStopStrings, StopStrings),
            Stream = true,
        };

        var promptToks = _tokenizer.Encode(prompt, addBos: _addBos, addEos: false);

        // A sub-agent is one-shot generation: it has no tool loop of its own, so
        // MaxAgentDepth limits nested {{agent:...}} calls made by the parent, not tools.
        // It runs on its own cache so the parent conversation stays warm.
        var sb = new System.Text.StringBuilder();
        if (_hasEngine)
        {
            await GenerateSubAgentOnEngineAsync(
                promptToks, sampleCfg, genCfg, sb, onSubFragment, ct);
        }
        else
        {
            IGenerator<K> generator = SubAgentGenerator(promptToks.Length, genCfg.MaxNewTokens);
            // Each delegation is a fresh one-shot task; do not let the previous
            // sub-agent context leak into this one.
            generator.ResetCache();
            await foreach (var fragment in generator.GenerateFromTokensAsync(promptToks, sampleCfg, genCfg, ct))
            {
                sb.Append(fragment);
                onSubFragment?.Invoke(fragment);
            }
        }

        return sb.ToString();
    }

    /// <summary>
    /// The CPU/local sub-agent generator: its own caches, bounded to the prompt
    /// so delegation cannot evict the parent conversation. Recreated only when a
    /// later task needs more room.
    /// </summary>
    private IGenerator<K> CreateBuilderGenerator(IKVCache[]? caches, int? maxCacheLen)
    {
        var builder = new T();
        _configureBuilder?.Configure(builder);
        return builder.CreateGenerator(
            _model, _tokenizer, _addBos, _addEos, caches, _seed, maxCacheLen);
    }

    private IGenerator<K> SubAgentGenerator(int promptTokens, int maxNewTokens)
    {
        int wanted = Math.Max(2048, promptTokens + maxNewTokens + 64);
        if (_maxCacheLen is { } cap)
            wanted = Math.Min(wanted, cap);

        if (_subAgentGenerator is null || _subAgentCacheLen < wanted)
        {
            _subAgentGenerator?.Dispose();
            _subAgentGenerator = _generatorFactory?.Invoke()
                ?? CreateBuilderGenerator(caches: null, wanted);
            _subAgentCacheLen = wanted;
        }

        return _subAgentGenerator;
    }

    /// <summary>
    /// Engine-backed sessions own one cache. Export the parent cache, run the
    /// one-shot sub-agent, then restore it so the next parent turn continues
    /// instead of re-prefilling the conversation. An engine that cannot export
    /// falls back to a reset, which was the old behaviour.
    /// </summary>
    private async Task GenerateSubAgentOnEngineAsync(
        int[] promptToks,
        SamplingConfig sampleCfg,
        GenerationConfig genCfg,
        System.Text.StringBuilder sb,
        Action<string>? onSubFragment,
        CancellationToken ct)
    {
        int[] parentTokens = _generator.CacheTokens?.ToArray() ?? [];
        await PreserveParentCacheAsync(_generator, _engine!, parentTokens, async () =>
        {
            _generator.ResetCache();
            await foreach (var fragment in _generator.GenerateFromTokensAsync(promptToks, sampleCfg, genCfg, ct))
            {
                sb.Append(fragment);
                onSubFragment?.Invoke(fragment);
            }
        });
    }

    /// <summary>
    /// Runs <paramref name="action"/> against a generator whose engine owns one
    /// cache, then restores the parent cache. Exposed to tests so the
    /// export/import contract is checked without a full model.
    /// </summary>
    internal static async Task PreserveParentCacheAsync(
        IGenerator<K> generator,
        IInferenceEngine engine,
        IReadOnlyList<int> parentTokens,
        Func<Task> action)
    {
        KVCacheSnapshot? snapshot = null;
        if (parentTokens.Count > 0)
        {
            try
            {
                snapshot = engine.ExportCache([.. parentTokens]);
            }
            catch
            {
                snapshot = null;
            }
        }

        try
        {
            await action();
        }
        finally
        {
            if (snapshot is not null)
            {
                engine.ImportCache(snapshot);
                generator.SetCacheTokens(parentTokens);
            }
        }
    }

    // Tool dispatch with IO interception

    // ── Phase 3: loop recovery and result formatting ─────────────────────

    /// <summary>Corrective retries allowed per turn for a malformed tool-call block.</summary>
    private const int MaxMalformedCallRetries = 2;

    /// <summary>Largest tool result, in characters, placed in the conversation before truncation.</summary>
    public int MaxToolResultChars { get; set; } = 16_000;

    /// <summary>
    /// Formats a tool result for the model: a header naming the tool and its key
    /// arguments, then the data as plain text. Errors are prefixed so they are not
    /// mistaken for data. Long output is cut with a note saying how much was dropped.
    /// </summary>
    internal string FormatToolResult(string toolName, JsonObject args, JsonObject result)
    {
        string status = result["status"]?.GetValue<string>() ?? "success";
        string body = result["data"]?.GetValue<string>()
            ?? result["message"]?.GetValue<string>()
            ?? result.ToJsonString();
        if (result["notes"] is JsonNode notes)
            body += "\n(" + notes.GetValue<string>() + ")";

        if (status == "error"
            && result["code"]?.GetValue<string>() is "unknown_tool" or "invalid_arguments")
        {
            var advice = BuildRetryAdvice(toolName, args, result);
            if (advice.Length > 0)
                body += "\n" + advice;
        }

        string header = $"[{toolName}" + KeyArguments(args) + "]";
        string text = status == "success"
            ? $"{header} {body}"
            : $"{header} ERROR: {body}";
        return Clip(text, MaxToolResultChars);
    }

    /// <summary>
    /// A format-correct example of the call the model should have made, shown
    /// after a missing/invalid argument or an unknown tool name. The model sees
    /// this as the tool result and retries within the same turn.
    /// </summary>
    private string BuildRetryAdvice(string toolName, JsonObject args, JsonObject result)
    {
        string? target = result["suggestedTool"]?.GetValue<string>();
        bool unknownTool = target is not null;
        target ??= IsRegisteredToolName(toolName) ? toolName : null;
        if (target is null) return "";

        var definition = FindToolDefinition(target);
        if (definition is null) return "";

        var declared = DeclaredArgumentNames(definition);
        var supplied = new JsonObject();
        foreach (var kv in args)
        {
            var matched = MatchArgumentName(kv.Key, declared, allowFuzzy: false);
            if (unknownTool && matched is null) continue;
            if (matched is not null && supplied.ContainsKey(matched)) continue;
            supplied[matched ?? kv.Key] = kv.Value?.DeepClone();
        }

        var filled = ToolCallExample.FillRequired(definition, supplied);
        string example = ToolCallExample.Build(_toolCallFormat, target, filled);
        return $"Did you mean: {example}";
    }

    /// <summary>The first few argument values, for the result header, e.g. " city=Paris".</summary>
    private static string KeyArguments(JsonObject args)
    {
        var parts = new List<string>();
        foreach (var kv in args.Take(3))
        {
            string value = kv.Value is JsonValue v && v.TryGetValue<string>(out var s) ? s : kv.Value?.ToJsonString() ?? "";
            if (value.Length > 40) value = value[..40] + "...";
            parts.Add($"{kv.Key}={value}");
        }
        return parts.Count == 0 ? "" : " " + string.Join(" ", parts);
    }

    /// <summary>A string argument by name, matched case-insensitively; empty when absent or not text.</summary>
    private static string ArgumentText(JsonObject args, string name)
    {
        foreach (var kv in args)
            if (string.Equals(kv.Key, name, StringComparison.OrdinalIgnoreCase)
                && kv.Value is JsonValue v && v.TryGetValue<string>(out var s))
                return s.Trim();
        return "";
    }

    private static JsonObject Success(string data) => new() { ["status"] = "success", ["data"] = data };
    private static JsonObject Error(string message) => new() { ["status"] = "error", ["message"] = message };

    private static string Clip(string text, int maxChars)
    {
        if (text.Length <= maxChars) return text;
        int dropped = text.Length - maxChars;
        return text[..maxChars] + $"\n[truncated: {dropped} more chars; ask for a smaller range or use offset/limit]";
    }

    /// <summary>
    /// A stable key for a call: tool name plus its arguments in canonical form, so the
    /// same call written with different spacing or key order is recognised as a repeat.
    /// </summary>
    internal static string CallKey(string toolName, JsonObject args)
    {
        var sorted = args.OrderBy(kv => kv.Key, StringComparer.Ordinal)
            .ToDictionary(kv => kv.Key, kv => kv.Value?.ToJsonString() ?? "null", StringComparer.Ordinal);
        return toolName + "|" + System.Text.Json.JsonSerializer.Serialize(sorted);
    }

    /// <summary>The corrective message for a tool-call block that did not parse. Shows the real format.</summary>
    private string MalformedCallCorrection()
    {
        string? example = _agentBuilder?.RegisteredToolNames.FirstOrDefault();
        return "Your last reply contained a tool call that could not be read. Reply again: " +
               "either answer the user in plain prose, or make exactly one call in the form shown under ## Tool Call Format" +
               (example is not null ? $" (for example, the {example} tool)." : ".") +
               " Do not repeat the broken call.";
    }

    /// <summary>True when the text holds a tool-call opener, closed or not.</summary>
    internal static bool ContainsToolCallMarkup(string text) =>
        text.Contains("<tool_call", StringComparison.Ordinal)
        || text.Contains("<function=", StringComparison.Ordinal)
        || text.Contains("[TOOL_CALLS]", StringComparison.Ordinal);

    private static string? FirstStringArgument(JsonObject args, params string[] names)
    {
        foreach (string name in names)
            if (args[name] is JsonValue value && value.GetValueKind() == JsonValueKind.String)
                return value.GetValue<string>();
        return null;
    }

    /// <summary>
    /// Activates the IO interceptors (if any) around <see cref="IAgentBuilder.CallToolAsync"/>,
    /// gating every file-system or network access through <see cref="PermissionCallback"/>.
    /// Interceptors are always deactivated in the finally block regardless of outcome.
    /// When <see cref="PermissionCallback"/> is null the interceptors are never activated.
    /// </summary>
    private async Task<JsonObject> DispatchToolAsync(
        string toolName, JsonObject toolCall, JsonObject args, CancellationToken ct)
    {
        async Task<bool> check(string tn, ToolCategory category, string resource, JsonObject callArgs)
        {
            var ctx = new ToolPermissionContext
            {
                ToolName = tn,
                Category = category,
                Resource = resource,
                Arguments = callArgs
            };
            var permission = await PermissionCallback(ctx).WaitAsync(ct);
            return permission == ToolPermission.Always;
        }

        // Built-in tools use System.IO/HttpClient directly rather than the
        // intercepting abstractions, so gate them before dispatch. Without this
        // DisableFileIO/DisableNetworkIO were effectively no-ops for the tools
        // SharpMind ships.
        if (_hasPermissionPolicy && _agentBuilder is not null)
        {
            // Plugin / external tool code can do IO that never passes through the
            // interceptors, so it is gated as a whole before it runs.
            if (_agentBuilder.IsExternalTool(toolName))
            {
                if (!await check(toolName, ToolCategory.General, toolName, args))
                    return new JsonObject
                    {
                        ["status"] = "error",
                        ["message"] = $"Permission denied: external tool '{toolName}' is not allowed in this session."
                    };
            }

            var category = _agentBuilder.GetToolCategory(toolName);
            if (category is ToolCategory.File or ToolCategory.Network)
            {
                string resource = FirstStringArgument(args, "path", "relativePath", "filePath", "file",
                    "directory", "dir", "url", "uri") ?? "";
                if (!await check(toolName, category, resource, args))
                    return new JsonObject
                    {
                        ["status"] = "error",
                        ["message"] = $"Permission denied: {category.ToString().ToLowerInvariant()} access is disabled for this session."
                    };
            }
        }

        // Activate interceptors only when we have a callback to wire them to
        if ((IoPermissionCheck?)check is not null)
        {
            _fileSystem?.Activate(toolName, args, check);
            _networkHandler?.Activate(toolName, args, check);
        }

        try
        {
            return await _agentBuilder!.CallToolAsync(toolCall, ct);
        }
        finally
        {
            // Always deactivate — tool must not retain IO access after the call
            _fileSystem?.Deactivate();
            _networkHandler?.Deactivate();
        }
    }
    public void Interrupt() => _turnCts?.Cancel();

    public async IAsyncEnumerable<ChatStreamEntry> GetResponseStreamAsync(
        string userInput,
        ChatArtifact[]? artifacts = null,
        [EnumeratorCancellation] CancellationToken ct = default)
    {
        ThrowIfDisposed();
        EnsureInitialized();

        _history.Add(new ChatMessage { Role = ChatRole.User, Content = userInput, Name = _userName, Artifacts = artifacts });
        InvalidateHistoryCache();

        await foreach (var entry in GenerateResponseStreamCoreAsync(artifacts, ct))
            yield return entry;
    }

    /// <summary>
    /// Generates from the history as-is. Used by server-style callers that have
    /// already replayed the full conversation, including a trailing tool result,
    /// and must not append a synthetic user turn.
    /// </summary>
    public async IAsyncEnumerable<ChatStreamEntry> ContinueResponseAsync(
        ChatArtifact[]? artifacts = null,
        [EnumeratorCancellation] CancellationToken ct = default)
    {
        await foreach (var entry in GenerateResponseStreamCoreAsync(artifacts, ct))
            yield return entry;
    }

    private async IAsyncEnumerable<ChatStreamEntry> GenerateResponseStreamCoreAsync(
        ChatArtifact[]? artifacts,
        [EnumeratorCancellation] CancellationToken ct)
    {
        ThrowIfDisposed();
        EnsureInitialized();

        // Agentic loop: keep generating until the model produces a plain response
        // rather than a tool call, or until MaxToolCallsPerTurn is reached.
        var seenCallKeys = new HashSet<string>(StringComparer.Ordinal);
        int malformedRetries = 0;
        bool finalAnswerPass = false;
        bool finalAnswerRetried = false;
        for (int toolCallCount = 0; ; toolCallCount++)
        {
            // Budget spent: give the model one turn to answer from the results it has,
            // with tool detection off, so the user always gets a reply.
            bool budgetSpent = toolCallCount >= MaxToolCallsPerTurn;
            if (budgetSpent && !finalAnswerPass)
            {
                finalAnswerPass = true;
                _history.Add(new ChatMessage
                {
                    Role = ResultRole,
                    Content = "You have used all the tool calls allowed for this request. Answer the user now, in plain prose, from the tool results above. Do not call any more tools."
                });
                InvalidateHistoryCache();
            }
            bool toolsAllowed = !finalAnswerPass;

            // Tokenise the *full logical* prompt — what the whole conversation
            // renders to right now. `promptToks` is used for budget checks,
            // compaction, and next turn's bookkeeping.
            int[] promptToks = _tokenizer.Encode(BuildPrompt(), addBos: false, addEos: false);

            // Context compaction
            var compactor = _agentBuilder?.Compactor;
            if (compactor is not null)
            {
                var cmpCtx = new CompactionContext
                {
                    History = _history,
                    CurrentTokenCount = promptToks.Length,
                    MaxTokens = MaxTokens,
                    Model = _model,
                    Tokenizer = _tokenizer,
                    SummarizeAsync = async (text) =>
                    {
                        var sb = new System.Text.StringBuilder();
                        var sumCfg = new GenerationConfig { MaxNewTokens = 256, Stream = false };
                        var sumSmp = new SamplingConfig { Temperature = 0, TopK = 1 };
                        await foreach (var frag in _generator.GenerateAsync(text, sumSmp, sumCfg))
                            sb.Append(frag);
                        return sb.ToString();
                    }
                };
                if (await compactor.ShouldCompactAsync(cmpCtx, ct) && await compactor.CompactAsync(cmpCtx, ct))
                {
                    InvalidateHistoryCache();
                    promptToks = _tokenizer.Encode(BuildPrompt(), addBos: false, addEos: false);
                }
            }

            if (promptToks.Length > MaxTokens)
                promptToks = TrimToFitContext(promptToks);

            if (promptToks.Length == 0)
                throw new InvalidOperationException("Prompt produced no token IDs; cannot generate.");

            int[] generatorInput = FeedForPrompt(promptToks);

            var constraint = CreateGrammarConstraint();
            bool grammarActive = constraint is not null;
            var sampleCfg = new SamplingConfig
            {
                Temperature = Temperature,
                TopK = TopK,
                TopP = TopP,
                Constraint = constraint,
            };

            var genCfg = new GenerationConfig
            {
                MaxNewTokens = MaxNewTokens,
                RepetitionPenalty = RepetitionPenalty,
                RepetitionWindow = RepetitionWindow,
                StopTokenIds = StopTokenIds ?? _tokenizer.GetEndOfGenerationIds(),
                StopStrings = MergeStopStrings(_formatter?.DefaultStopStrings, StopStrings),
                SlidingWindowSize = 0,
                PromptLookupDraft = PromptLookupDraft,
                MtpDraft = MtpDraft,
                MtpDraftTokens = MtpDraftTokens,
                Stream = true,
            };

            // Stream tokens
            _responseBuffer.Clear();
            _markupFilter.Reset();
            _thinkTail = "";
            var visibleBuilder = new System.Text.StringBuilder();
            List<ChatArtifact> responseArtifacts = [];

            // Streaming view of the visible text: `shownThrough` is how much has
            // been emitted, `droppedThrough` how much has been conclusively
            // classified as a fabricated tool-result envelope and suppressed.
            // A response that is still a pure JSON object is held back until it
            // resolves into either the envelope (dropped) or real prose (shown).
            int shownThrough = 0;
            int droppedThrough = 0;

            // When a native JSON tool-call object names a registered tool, the
            // whole turn is tool machinery: anything a small model emits after
            // the object is it answering before the result arrives (and would
            // duplicate what the tool itself will show). Set once, then the rest
            // of the turn is suppressed; the tool loop dispatches and regenerates.
            bool dropTurnTail = false;
            bool stopAfterFragment = false;
            bool suppressedFailedCall = false;

            // Seed think-block detection from the rendered prompt, not just the
            // generated stream. Qwen3 and DeepSeek-R1 templates embed <think>\n
            // in the assistant prefix — the model never generates the opening tag,
            // so the stream-only check below would never fire.
            _inThinkBlock = PromptContainsUnclosedThinkTag();

            _turnCts?.Dispose();
            _turnCts = new CancellationTokenSource();
            using var linkedCts = CancellationTokenSource.CreateLinkedTokenSource(ct, _turnCts.Token);

            _progress?.Report(0f);
            int genFrags = 0;
            _prefillProgressQueue.Clear();
            LastPrefillTokenCount = generatorInput.Length;

            await foreach (var fragment in _generator.GenerateFromTokensAsync(generatorInput, sampleCfg, genCfg, linkedCts.Token))
            {
                // The generator prefills synchronously before yielding the first
                // fragment, so every progress callback for this turn is already
                // queued by now — surface it before the streamed text.
                foreach (var prefillEntry in DrainPrefillProgress())
                    yield return prefillEntry;

                _responseBuffer.Append(fragment);

                genFrags++;
                if (_progress is not null && genFrags % 5 == 0)
                    _progress.Report(Math.Min(genFrags / (float)genCfg.MaxNewTokens, 0.95f));

                // Safety: detect single-character repetition loop and stop
                if (_responseBuffer.Length >= 8)
                {
                    char last = _responseBuffer[^1];
                    bool loop = true;
                    for (int i = 2; i <= 8; i++)
                        if (_responseBuffer[^i] != last) { loop = false; break; }
                    if (loop) break;
                }

                // Detect <think> / </think> tag boundaries across fragments: the
                // block is open when the last opening tag comes after the last
                // closing one. Until the reply contains either tag the state seeded
                // from the prompt stands (Qwen3/DeepSeek-R1 templates open the block
                // in the assistant prefix). Checking only "contains <think>" here
                // used to re-arm on the already-closed tag, so every other token
                // after a think block was flagged as thinking.
                {
                    string thinkScan = _thinkTail + fragment;
                    int lastOpen = thinkScan.LastIndexOf("<think>", StringComparison.Ordinal);
                    int lastClose = thinkScan.LastIndexOf("</think>", StringComparison.Ordinal);
                    if (lastOpen >= 0 || lastClose >= 0)
                        _inThinkBlock = lastOpen > lastClose;
                    _thinkTail = thinkScan.Length <= 16 ? thinkScan : thinkScan[^16..];
                }


// Strip tag/tool markup from the whole accumulated buffer — never
                // from the fragment alone — so content split across fragments is
                // suppressed consistently and stray <tool_call> markup cannot leak
                // into the UI as prose.
                // Incremental sanitizer: append only the new visible fragment.
                // The old whole-buffer ToString + Replace + regex pass was O(n^2)
                // over a long response and dominated host-side time in tool loops.
                visibleBuilder.Append(_markupFilter.Append(fragment));
                string? visible = !grammarActive && shownThrough == 0 && droppedThrough == 0
                    && visibleBuilder.Length > 0
                    ? visibleBuilder.ToString()
                    : null;

                // Hold back a response that is still a pure JSON value on the
                // first pass: it might be the fabricated tool-result envelope,
                // which must not be shown. Once anything real commits (prose, a
                // non-envelope JSON answer) emission resumes normally.
                if (visible is not null)
                {
                    // A tool-result header in the making is held until it is known to be real
                    // prose or a fabricated result; see HoldsToolResultHeader.
                    if (HoldsToolResultHeader(visible))
                        continue;

                    int start = 0;
                    while (start < visible.Length && char.IsWhiteSpace(visible[start])) start++;
                    if (start < visible.Length && (visible[start] == '{' || visible[start] == '['))
                    {
                        int valueEnd = FindJsonValueEnd(visible, start);
                        if (valueEnd < 0)
                        {
                            // The value is still open — it might yet close into
                            // the envelope, so hold everything back for now.
                            continue;
                        }
                        string jsonValue = visible[start..valueEnd];
                        if (string.IsNullOrWhiteSpace(visible[valueEnd..]) && IsFabricatedToolResultJson(jsonValue))
                        {
                            // Conclusively the envelope — drop it for good.
                            droppedThrough = valueEnd;
                        }
                        else if (_toolCallFormat != ToolCallFormat.None
                                 && TryParseJsonObject(jsonValue, out var heldCall))
                        {
                            // A leading call-shaped object ({"tool"/{"name"}+
                            // "arguments"}) is tool machinery, whether it is
                            // followed by prose (small models keep narrating after
                            // the object) or stands alone — never show it. It is
                            // either dispatched below or, if malformed, the
                            // stream still suppresses the attempt.
                            //
                            // Native JSON formats (Qwen/Mistral/Llama3/Gemma)
                            // contract the object alone: a registered tool call
                            // means the turn ends and the tool loop regenerates.
                            // Text after the object is the model answering before
                            // the result — suppress the whole tail so it cannot
                            // duplicate what the tool will show. SharpMind keeps
                            // the object-only drop so narration around tags stays.
                            string heldTool = heldCall?["tool"]?.GetValue<string>() ?? "";
                            if (_toolCallFormat != ToolCallFormat.SharpMind
                                && _agentBuilder is not null
                                && _agentBuilder.RegisteredToolNames.Contains(heldTool))
                            {
                                dropTurnTail = true;
                            }
                            else
                            {
                                droppedThrough = valueEnd;
                                // Small models often trail an extra stray '}'
                                // (sometimes several) after the object they just
                                // closed — swallow immediately-following closers
                                // and whitespace so machinery cannot leak as prose.
                                while (droppedThrough < visible.Length
                                       && (visible[droppedThrough] == '}' || visible[droppedThrough] == ']'
                                           || char.IsWhiteSpace(visible[droppedThrough])))
                                    droppedThrough++;
                            }
                        }
                        else if ((_toolCallFormat is ToolCallFormat.Qwen
                                  or ToolCallFormat.Mistral
                                  or ToolCallFormat.Llama3
                                  or ToolCallFormat.Gemma)
                                 && IsFailedNativeCallAttempt(jsonValue))
                        {
                            // A bare {"name":...} object with no "arguments" block
                            // is a failed tool-call attempt from a small
                            // native-JSON model (the qwen2-0.5B "Troll Troll"
                            // shape), not a prose answer. Suppress it; the turn
                            // then regenerates with a correction below.
                            droppedThrough = valueEnd;
                            while (droppedThrough < visible.Length
                                   && (visible[droppedThrough] == '}' || visible[droppedThrough] == ']'
                                       || char.IsWhiteSpace(visible[droppedThrough])))
                                droppedThrough++;
                            suppressedFailedCall = true;
                        }
                    }
                }

                // Native-JSON models often keep decoding after the closing brace
                // of a tool call. Stop as soon as a complete, registered call is
                // present instead of paying for up to MaxNewTokens extra tokens.
                if (_toolCallFormat is ToolCallFormat.Qwen
                    or ToolCallFormat.QwenXml
                    or ToolCallFormat.Mistral
                    or ToolCallFormat.Llama3
                    or ToolCallFormat.Gemma
                    && !grammarActive
                    && !_inThinkBlock
                    && (fragment.Contains('}') || fragment.Contains('>'))
                    && TryGetCompleteRegisteredToolCall(out _))
                {
                    // XML calls end at </tool_call>; the markup filter has already
                    // removed the block, so any visible text is prose before it.
                    // Emit that prose, then stop. JSON formats keep dropping the
                    // whole tail, since prose before a raw JSON call may be JSON.
                    if (_toolCallFormat == ToolCallFormat.QwenXml) stopAfterFragment = true;
                    else dropTurnTail = true;
                }

                if (dropTurnTail) break;

                int emitStart = Math.Max(shownThrough, droppedThrough);
                if (emitStart >= visibleBuilder.Length)
                {
                    if (stopAfterFragment) break;
                    continue;
                }
                string delta = visibleBuilder.ToString(emitStart, visibleBuilder.Length - emitStart);
                shownThrough = visibleBuilder.Length;

                // Always yield the real token content — the UI decides whether to
                // display vs suppress thinking tokens via ShowThinking.
                var ids = _generator.CurrentGeneratedIds;
                int? tokenId = ids != null && ids.Count > 0 ? ids[^1] : null;
                yield return new ChatStreamEntry
                {
                    Status = _inThinkBlock ? ChatStatus.Thinking : ChatStatus.Responding,
                    Token = delta,
                    IsComplete = false,
                    TokensPerSecond = _generator.TokensPerSecond,
                    TimeToFirstToken = _generator.TimeToFirstToken,
                    TokenId = tokenId,
                };
                if (stopAfterFragment) break;
            }

            _progress?.Report(1f);
            visibleBuilder.Append(_markupFilter.Flush());
            var responseText = _responseBuffer.ToString();

            // Final call on a response held back as a possible JSON envelope that
            // never resolved while streaming: a genuine pure-JSON reply (or a
            // truncated JSON blob) still gets delivered; a fabricated envelope is
            // dropped below by the normal-response sanitization.
            if (!dropTurnTail && shownThrough == 0 && droppedThrough == 0 && responseText.Length > 0
                && !IsFabricatedToolResultJson(SanitizeToolMarkup(responseText))
                && !LooksLikeFailedToolAttempt(responseText)
                && !IsFabricatedToolResultText(responseText))
            {
                // Use the incremental filter's output (already markup-free, flushed
                // above). Sanitising the raw buffer leaked bare XML tool blocks.
                string held = SanitizeToolMarkup(visibleBuilder.ToString());
if (held.Length > 0)
                    yield return new ChatStreamEntry
                    {
                        Status = _inThinkBlock ? ChatStatus.Thinking : ChatStatus.Responding,
                        Token = held,
                        IsComplete = false,
                    };
            }

            // A suppressed failed tool-call attempt — a bare {"name":...} object
            // with no "arguments" block and nothing else shown — was pure tool
            // machinery that never became a call. Correct the model and regenerate
            // so the user receives plain prose instead of an empty turn.
            if (suppressedFailedCall && shownThrough == 0 && malformedRetries < MaxMalformedCallRetries && toolsAllowed)
            {
                malformedRetries++;
                _history.Add(new ChatMessage
                {
                    Role = ResultRole,
                    Content = "Your previous reply was discarded: it contained a JSON object with a \"name\" field but no \"arguments\" block, which is not a valid tool call. Do not emit any JSON. Answer the user's request directly in plain prose, as if tools did not exist."
                });
                InvalidateHistoryCache();
                continue;
            }

            // The model wrote a tool result itself, in the header form the runtime uses. Ask it
            // to make the real call instead, within the same bounded retries as a malformed call.
            if (toolsAllowed
                && !grammarActive
                && _agentBuilder is not null
                && _agentBuilder.RegisteredToolNames.Count > 0
                && IsFabricatedToolResultText(responseText)
                && malformedRetries < MaxMalformedCallRetries)
            {
                malformedRetries++;
                _history.Add(ChatMessage.Agent(responseText, _agentBuilder?.AgentName));
                _history.Add(new ChatMessage
                {
                    Role = ResultRole,
                    Content = "That was not a tool result; you cannot write one. If the request needs a tool, make the call in the form shown under ## Tool Call Format. Otherwise answer in plain prose."
                });
                InvalidateHistoryCache();
                continue;
            }

            // A tool-call block that never parsed (bad JSON, unknown shape) must not become
            // an empty turn. Show the real format and regenerate, at most twice per turn.
            if (toolsAllowed
                && !grammarActive
                && _agentBuilder is not null
                && _agentBuilder.RegisteredToolNames.Count > 0
                && _toolCallFormat != ToolCallFormat.None
                && ContainsToolCallMarkup(responseText)
                && !TryParseCall(responseText, out _)
                && malformedRetries < MaxMalformedCallRetries)
            {
                malformedRetries++;
                _history.Add(ChatMessage.Agent(responseText, _agentBuilder?.AgentName));
                _history.Add(new ChatMessage { Role = ResultRole, Content = MalformedCallCorrection() });
                InvalidateHistoryCache();
                continue;
            }

            // Delegation as a tool: delegate(agent, task) runs the named sub-agent, with the
            // same depth limit and result feedback as the {{agent:...}} text form.
            if (!grammarActive
                && _agentBuilder is not null
                && _agentBuilder.AgentsEnabled
                && toolsAllowed
                && TryParseCall(responseText, out var delegateCall)
                && delegateCall is not null
                && delegateCall["tool"]?.GetValue<string>() == "delegate")
            {
                IAgentBuilder agentBuilder = _agentBuilder!;
                var delegateArgs = delegateCall["arguments"]!.AsObject();
                string delegateName = ArgumentText(delegateArgs, "agent");
                string task = ArgumentText(delegateArgs, "task");
                agentBuilder.RegisteredAgents.TryGetValue(delegateName, out var delegateAgent);

                _history.Add(ChatMessage.Agent(responseText, agentBuilder.AgentName));
                InvalidateHistoryCache();

                string delegateResult;
                if (delegateAgent is null || task.Length == 0)
                {
                    delegateResult = FormatToolResult("delegate", delegateArgs, Error(
                        delegateAgent is null
                            ? $"Unknown agent '{delegateName}'. Valid agents: {string.Join(", ", agentBuilder.RegisteredAgents.Keys)}."
                            : "The task is empty. Pass the complete sub-task in 'task'."));
                }
                else if (_currentDepth >= MaxAgentDepth)
                {
                    delegateResult = FormatToolResult("delegate", delegateArgs, Error(
                        $"Maximum agent depth ({MaxAgentDepth}) reached. Cannot delegate further."));
                }
                else
                {
                    yield return new ChatStreamEntry
                    {
                        Status = ChatStatus.Executing,
                        Token = delegateName,
                        IsComplete = false,
                        TokensPerSecond = _generator.TokensPerSecond,
                        TimeToFirstToken = _generator.TimeToFirstToken
                    };

                    _currentDepth++;
                    try
                    {
                        var answer = await ExecuteSubAgentAsync(delegateAgent, task, null, null, null, linkedCts.Token);
                        delegateResult = FormatToolResult("delegate", delegateArgs, Success(answer));
                    }
                    finally
                    {
                        _currentDepth--;
                    }
                }

                _history.Add(new ChatMessage { Role = ResultRole, Content = delegateResult });
                InvalidateHistoryCache();
                continue;
            }

            // Tool call detection. Guarded on RegisteredToolNames.Count > 0 and a known
            // call format so a session launched with tools disabled, an agent
            // builder with no registered tools, or an unknown model (None) can
            // never enter the tool-call loop, even if the model hallucinates a
            // <tool_call> tag or an envelope.
            if (!grammarActive
                && _agentBuilder is not null
                && _agentBuilder.RegisteredToolNames.Count > 0
                && _toolCallFormat != ToolCallFormat.None
                && toolsAllowed
                && TryParseCall(responseText, out var toolCall)
                && toolCall is not null)
            {
                var toolName = toolCall["tool"]!.GetValue<string>();
                var args = toolCall["arguments"]!.AsObject();

                // The same call again within one turn: the model already has this result.
                // Tell it so, rather than running the tool a second time.
                string callKey = CallKey(toolName, args);
                if (!seenCallKeys.Add(callKey))
                {
                    _history.Add(ChatMessage.Agent(responseText, _agentBuilder?.AgentName));
                    _history.Add(new ChatMessage
                    {
                        Role = ResultRole,
                        Content = $"You already called {toolName} with these arguments and have its result above. Answer the user from that result now; do not call it again."
                    });
                    InvalidateHistoryCache();
                    continue;
                }

                // Record the model's tool-call turn in history for the formatter
                _history.Add(ChatMessage.Agent(responseText, _agentBuilder?.AgentName));
                InvalidateHistoryCache();

                // Signal to the UI that a tool is about to execute
                yield return new ChatStreamEntry
                {
                    Status = ChatStatus.Executing,
                    Token = toolName,
                    IsComplete = false,
                    TokensPerSecond = _generator.TokensPerSecond,
                    TimeToFirstToken = _generator.TimeToFirstToken
                };

                // External interception seam. When set, the host decides what
                // happens to this call before the native agent dispatches it.
                if (ProcessToolRequest is not null)
                {
                    var external = await ProcessToolRequest(toolName, args, linkedCts.Token);
                    switch (external.Outcome)
                    {
                        case ToolRequestOutcome.Handled:
                            // The host ran the tool; feed its result back and
                            // continue the agentic loop as usual.
                            _history.Add(new ChatMessage
                            {
                                Role = ResultRole,
                                Content = FormatToolResult(toolName, args,
                                    Success(external.Result ?? ""))
                            });
                            InvalidateHistoryCache();
                            continue;

                        case ToolRequestOutcome.ReturnToCaller:
                            // Hand the whole call back to the caller and end the
                            // turn without dispatching or feeding a result back.
                            yield return new ChatStreamEntry
                            {
                                Status = ChatStatus.ToolCall,
                                Token = toolName,
                                ToolCall = toolCall,
                                IsComplete = true,
                                TokensPerSecond = _generator.TokensPerSecond,
                                TimeToFirstToken = _generator.TimeToFirstToken
                            };
                            yield break;

                        case ToolRequestOutcome.Defer:
                        default:
                            // The host did not handle it; fall through to the
                            // native agent dispatch (with File/Network gating).
                            break;
                    }
                }

                // Dispatch with IO interception — interceptors gate any actual
                // file/network access the tool makes through PermissionCallback.
                // If PermissionCallback is null, interceptors are never activated.
                var toolResult = await DispatchToolAsync(toolName, toolCall, args, linkedCts.Token);

                // Feed the result back as a system message for the next generation pass
                _history.Add(new ChatMessage
                {
                    Role = ResultRole,
                    Content = FormatToolResult(toolName, args, toolResult)
                });
                InvalidateHistoryCache();
                continue;                   // generate again with enriched history
            }

            // Agent call detection ({{agent:...}} format)
            if (_agentBuilder is not null
                && _agentBuilder.AgentsEnabled
                && toolsAllowed
                && _currentDepth < MaxAgentDepth
                && TryParseAgentTag(responseText, out var agentName, out var agentTemp, out var agentSeed, out var agentQuery)
                && agentName is not null && agentQuery is not null
                && _agentBuilder.RegisteredAgents.TryGetValue(agentName, out var subAgent))
            {
                // Record the model's agent-call turn in history
                _history.Add(ChatMessage.Agent(responseText));
                InvalidateHistoryCache();

                // Signal which agent is about to execute
                yield return new ChatStreamEntry
                {
                    Status = ChatStatus.Executing,
                    Token = agentName,
                    IsComplete = false,
                    TokensPerSecond = _generator.TokensPerSecond,
                    TimeToFirstToken = _generator.TimeToFirstToken
                };

                // Execute sub-agent with depth tracking, streaming Researching tokens
                _currentDepth++;
                var subChannel = Channel.CreateUnbounded<ChatStreamEntry>();

                async Task<string> RunSubAgentAsync()
                {
                    try
                    {
                        return await ExecuteSubAgentAsync(
                            subAgent, agentQuery, agentTemp, agentSeed,
                            fragment => subChannel.Writer.TryWrite(new ChatStreamEntry
                            {
                                Status = ChatStatus.Researching,
                                Token = fragment,
                                IsComplete = false,
                                TokensPerSecond = _generator.TokensPerSecond,
                                TimeToFirstToken = _generator.TimeToFirstToken
                            }),
                            linkedCts.Token);
                    }
                    finally
                    {
                        subChannel.Writer.TryComplete();
                    }
                }

                var subTask = RunSubAgentAsync();

                await foreach (var entry in subChannel.Reader.ReadAllAsync(linkedCts.Token))
                    yield return entry;

                string agentResult;
                try
                {
                    agentResult = await subTask;
                }
                finally
                {
                    _currentDepth--;
                }

                // Feed the result back as a system message
                _history.Add(new ChatMessage
                {
                    Role = ResultRole,
                    Content = FormatToolResult(agentName, [], Success(agentResult))
                });
                InvalidateHistoryCache();
                continue;                   // generate again with enriched history
            }

            // Depth limit reached — inform the model
            if (_agentBuilder is not null
                && _agentBuilder.AgentsEnabled
                && toolsAllowed
                && _currentDepth >= MaxAgentDepth
                && TryParseAgentTag(responseText, out _, out _, out _, out _))
            {
                _history.Add(ChatMessage.Agent(responseText, _agentBuilder?.AgentName));
                _history.Add(new ChatMessage
                {
                    Role = ResultRole,
                    Content = FormatToolResult("delegate", [], Error($"Maximum agent depth ({MaxAgentDepth}) reached. Cannot delegate further."))
                });
                InvalidateHistoryCache();
                continue;
            }

            // The model tried to call a tool after the budget was spent. That call is not run,
            // and an empty turn would leave the user without a reply, so ask once more for
            // a plain answer. The retry is bounded by the final-pass flag.
            if (finalAnswerPass && !finalAnswerRetried && ContainsToolCallMarkup(responseText)
                || finalAnswerPass && !finalAnswerRetried && TryParseCall(responseText, out _))
            {
                finalAnswerRetried = true;
                _history.Add(ChatMessage.Agent(responseText, _agentBuilder?.AgentName));
                _history.Add(new ChatMessage
                {
                    Role = ResultRole,
                    Content = "Tool calls are no longer allowed. Answer the user in plain prose now, using only the results above."
                });
                InvalidateHistoryCache();
                continue;
            }

            // Normal (non-tool) response — sanitized so tool machinery that never
            // became a call (stray <tool_call> markup, or a response that is only
            // the fabricated tool-result envelope) is not persisted as prose.
            responseText = SanitizeToolMarkup(responseText);
            if (IsFabricatedToolResultJson(responseText))
                responseText = string.Empty;
            if (LooksLikeFailedToolAttempt(responseText))
                responseText = string.Empty;
            // A fabricated result that outlived its retries is not shown or stored.
            if (IsFabricatedToolResultText(responseText))
                responseText = string.Empty;
            // A turn must never end silently. If the model's output was all machinery
            // (a broken call it could not fix, or a refused call), say so in plain words.
            if (responseText.Length == 0 && _responseBuffer.Length > 0 && shownThrough == 0)
            {
                responseText = "I couldn't complete that request with the tools available. Could you rephrase it or give me more detail?";
                yield return new ChatStreamEntry
                {
                    Status = ChatStatus.Responding,
                    Token = responseText,
                    IsComplete = false,
                    TokensPerSecond = _generator.TokensPerSecond,
                    TimeToFirstToken = _generator.TimeToFirstToken,
                };
            }
            if (responseText.Length > 0)
            {
                var agentMsg = ChatMessage.Agent(responseText, _agentBuilder?.AgentName);
                if (responseArtifacts.Count > 0)
                    agentMsg.Artifacts = [.. responseArtifacts];
                _history.Add(agentMsg);
                InvalidateHistoryCache();
            }

            yield return new ChatStreamEntry
            {
                Status = ChatStatus.Complete,
                IsComplete = true,
                TokensPerSecond = _generator.TokensPerSecond,
                TimeToFirstToken = _generator.TimeToFirstToken
            };

            break;
        }
    }

    public async Task<ChatMessage[]> StartChatAsync(Func<Task<ChatMessage>> prompt, Action<ChatStreamEntry> response, CancellationToken token = default)
    {
        EnsureInitialized();
        while (!token.IsCancellationRequested)
        {
            response(new ChatStreamEntry { Status = ChatStatus.Waiting, IsComplete = false });
            var input = await prompt();
            if (token.IsCancellationRequested)
            {
                response(new ChatStreamEntry { Status = ChatStatus.Interrupted, IsComplete = true, TokensPerSecond = _generator.TokensPerSecond, TimeToFirstToken = _generator.TimeToFirstToken });
                break;
            }
            if (string.IsNullOrWhiteSpace(input.Content)) continue;

            // Soft recovery: inject pending draft from previous interruption
            if (_pendingDraft is not null)
            {
                var draft = _pendingDraft;
                _pendingDraft = null;
                AddMessage(new ChatMessage
                {
                    Role = ChatRole.System,
                    Content = $"[Resume from interruption]\nThe assistant was interrupted while generating:\n\n{draft}\n\nContinue seamlessly from where it left off.",
                    Metadata = new Dictionary<string, string> { ["type"] = "resume_draft" }
                });
            }

            // Pre-process user input (pre-processor can modify input.Content, input.Artifacts, etc. in place)
            if (_preProcessor is not null)
                await _preProcessor.ProcessAsync(input, _history, token);

            try
            {
                await foreach (var entry in GetResponseStreamAsync(input.Content, input.Artifacts, token))
                {
                    response(entry);
                    TokensPerSecond = entry.TokensPerSecond;
                    TimeToFirstToken = entry.TimeToFirstToken;
                }

                if (_postProcessor is not null && _history.Count > 0 && _history[^1].Role == ChatRole.Agent)
                    await _postProcessor.ProcessAsync(_history[^1], _history, token);
            }
            catch (OperationCanceledException)
            {
                if (_responseBuffer.Length > 0)
                    _pendingDraft = _responseBuffer.ToString();
                response(new ChatStreamEntry { Status = ChatStatus.Interrupted, IsComplete = true, TokensPerSecond = _generator.TokensPerSecond, TimeToFirstToken = _generator.TimeToFirstToken });
                if (token.IsCancellationRequested) break;
                continue;
            }
            catch (Exception ex)
            {
                // Still caught so a host UI is not torn down by a bad turn, but the
                // reason travels with the entry now: swallowing it made an internal
                // failure look identical to an empty answer.
                response(new ChatStreamEntry { Status = ChatStatus.Interrupted, IsComplete = true, TokensPerSecond = _generator.TokensPerSecond, TimeToFirstToken = _generator.TimeToFirstToken, Error = $"{ex.GetType().Name}: {ex.Message}" });
                break;
            }

        }
        return [.. _history];
    }

    /// <summary>
    /// Converts queued prefill-progress fractions into stream entries shown in
    /// the host UI's status line ("Prefilling 50.25%"). Returns nothing when the
    /// prompt was short enough to prefill in a single chunk (no progress events
    /// were reported) or when the KV cache was extended incrementally.
    /// </summary>
    private IEnumerable<ChatStreamEntry> DrainPrefillProgress()
    {
        while (_prefillProgressQueue.TryDequeue(out double fraction))
        {
            yield return new ChatStreamEntry
            {
                Status = ChatStatus.Updating,
                Token = $"Prefilling {fraction * 100:F2}%",
                IsComplete = false,
            };
        }
    }

    public async Task<ChatMessage[]> StartChatAsync(Func<ChatMessage> prompt, Action<ChatStreamEntry> response, CancellationToken token = default)
        => await StartChatAsync(() => Task.FromResult(prompt()), response, token);

    public async Task<ChatMessage[]> StartChatAsync(Func<Task<string>> prompt, Action<string> response, CancellationToken token = default)
        => await StartChatAsync(async () => new ChatMessage { Content = await prompt(), Role = ChatRole.User, Name = _userName }, (e) =>
        {
            if (e.Token is { Length: > 0 } delta) response(delta);
        }, token);

    public async Task<ChatMessage[]> StartChatAsync(Func<string> prompt, Action<string> response, CancellationToken token = default)
        => await StartChatAsync(() => new ChatMessage { Content = prompt(), Role = ChatRole.User, Name = _userName }, (e) =>
        {
            if (e.Token is { Length: > 0 } delta) response(delta);
        }, token);

    public ChatSessionSnapshot GetSnapshot()
    {
        ThrowIfDisposed();
        KVCacheSnapshot? kvCache = null;
        var cacheTokens = _generator?.CacheTokens;
        if (_hasEngine && _engine is not null && cacheTokens is not null && cacheTokens.Count > 0)
        {
            // Engine-backed caches have no per-layer host blob (EngineKVCacheView throws);
            // the whole-engine snapshot is the engine's own responsibility.
            kvCache = _engine.ExportCache([.. cacheTokens]);
        }
        else if (ActiveCaches is { Length: > 0 } ac && cacheTokens is not null && cacheTokens.Count > 0)
        {
            var layers = new List<byte[]>();
            bool anyData = false;
            foreach (var cache in ac)
            {
                var blob = cache.SnapshotBytes();
                if (blob is not null) { layers.Add(blob); anyData = true; }
                else layers.Add([]);
            }
            if (anyData)
                kvCache = new KVCacheSnapshot
                {
                    PromptHash = KVCacheSnapshot.HashPromptTokens([.. cacheTokens]),
                    PromptTokenCount = cacheTokens.Count,
                    PromptTokens = [.. cacheTokens],
                    Layers = layers
                };
        }
        return new ChatSessionSnapshot
        {
            History = [.. _history],
            PendingDraft = _pendingDraft,
            KVCache = kvCache
        };
    }

    public void RestorePrefix(ChatSessionSnapshot snapshot, IReadOnlyList<ChatMessage> history)
    {
        ThrowIfDisposed();
        ArgumentNullException.ThrowIfNull(snapshot);
        ArgumentNullException.ThrowIfNull(history);

        // Unlike LoadSnapshot, the caller owns the message order here (system
        // prompt included): a request's history is replayed verbatim so the prompt
        // it renders is the same shape the cached tokens were produced from.
        // Re-adding the system prompt after a LoadSnapshot put it *after* the
        // restored turns, which broke the token prefix and silently disabled reuse.
        _history.Clear();
        _pendingDraft = snapshot.PendingDraft;

        if (_agentBuilder != null)
        {
            foreach (string prompt in _agentBuilder.AdditionalSystemPrompts)
                _history.Add(new ChatMessage { Role = ChatRole.System, Content = prompt });
            _history.Add(new ChatMessage { Role = ChatRole.System, Content = _agentBuilder.BuildAgentPrompt() });
        }

        foreach (var message in history)
            _history.Add(message);

        InvalidateHistoryCache();
        _generator.ResetCache();
        _pendingKvCacheSnapshot = snapshot.KVCache;
    }

    public void LoadSnapshot(ChatSessionSnapshot snapshot)
    {
        ThrowIfDisposed();
        ArgumentNullException.ThrowIfNull(snapshot);

        _history.Clear();
        _pendingDraft = snapshot.PendingDraft;

        if (_agentBuilder != null)
        {
            foreach (string prompt in _agentBuilder.AdditionalSystemPrompts)
                _history.Add(new ChatMessage { Role = ChatRole.System, Content = prompt });
            _history.Add(new ChatMessage { Role = ChatRole.System, Content = _agentBuilder.BuildAgentPrompt() });
        }

        foreach (var msg in snapshot.History)
            if (msg.Role != ChatRole.System)
                _history.Add(msg);
        InvalidateHistoryCache();
        _generator.ResetCache();

        // Restore KV-cache state if the snapshot carried one.
        // The hash check in WarmupPrefillAsync decides whether to use it.
        _pendingKvCacheSnapshot = snapshot.KVCache;
    }

    public static readonly JsonSerializerOptions IndentedEnumConverter = new()
    {
        WriteIndented = true,
        Converters = { new System.Text.Json.Serialization.JsonStringEnumConverter() }
    };
    public static readonly JsonSerializerOptions EnumConverter = new()
    {
        Converters = { new System.Text.Json.Serialization.JsonStringEnumConverter() }
    };
    public async Task SaveAsync(string path, CancellationToken ct = default)
    {
        ThrowIfDisposed();
        var snapshot = GetSnapshot();
        var json = JsonSerializer.Serialize(snapshot, IndentedEnumConverter);
        await File.WriteAllTextAsync(path, json, ct);
    }

    public static async Task LoadSnapshotAsync(string path, ChatSession<T, K> session, CancellationToken ct = default)
    {
        var json = await File.ReadAllTextAsync(path, ct);
        var snapshot = JsonSerializer.Deserialize<ChatSessionSnapshot>(json, EnumConverter)
            ?? throw new InvalidOperationException("Failed to deserialize session snapshot.");
        session.LoadSnapshot(snapshot);
    }
}
