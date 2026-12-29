using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.DependencyInjection.Extensions;
using SharpMind.Inference;
using SharpMind.Server.Features;

namespace SharpMind.Server;

/// <summary>
/// KV-cache implementation for hosted, non-batched chat sessions. The hosted
/// generator stays <c>StandardGeneratorBuilder</c>: Medusa needs trained heads
/// and is deliberately local-only, and speculative decoding needs a configured
/// draft model. Chat batching owns its own rows, so this setting applies only
/// when chat batching is off.
/// </summary>
public enum HostedKvCache
{
    /// <summary>Flat pre-allocated buffer. Baseline and always safe.</summary>
    Standard,
    /// <summary>Half-precision KV storage. Half the memory and bandwidth, near-lossless.</summary>
    F16,
    /// <summary>Page/block allocation. Lower memory and often faster for many or growing sequences.</summary>
    Paged,
    /// <summary>Q8_0 cache. Lower memory, but may change greedy output; gate behind a quality check.</summary>
    QuantizedQ8_0,
    /// <summary>Int8 keys/values. About a quarter of Standard memory, but may change greedy output.</summary>
    Int8
}

/// <summary>
/// Options for configuring the SharpMind HTTP server. Set via the builder
/// API (highest priority), CLI args, or appsettings.json.
/// </summary>
public sealed class SharpMindServerOptions
{
    /// <summary>
    /// Directory to scan for model files (.gguf, .smm). When empty, defaults to
    /// <c>~/SharpMind/Models</c> (resolved from the user profile at runtime).
    /// </summary>
    public string ModelsDir { get; set; } = "";

    /// <summary>
    /// HTTP port the server listens on. Defaults to 11435.
    /// </summary>
    public int Port { get; set; } = 11435;

    /// <summary>
    /// Hostname or IP address to bind to. Defaults to "localhost".
    /// Set to "0.0.0.0" to listen on all interfaces.
    /// </summary>
    public string Host { get; set; } = "localhost";

    /// <summary>
    /// Resolve the effective models directory. Empty falls back to ~/SharpMind/Models.
    /// </summary>
    public string ResolvedModelsDir =>
        string.IsNullOrWhiteSpace(ModelsDir)
            ? Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "SharpMind", "Models")
            : ModelsDir;

    /// <summary>
    /// When true, tool calls that perform file system IO are denied.
    /// </summary>
    public bool DisableFileIO { get; set; }

    /// <summary>
    /// When true, tool calls that perform network IO are denied.
    /// </summary>
    public bool DisableNetworkIO { get; set; }

    /// <summary>
    /// Optional cap on KV cache length. When null, auto-caps by available
    /// memory. Set via --max-cache-len CLI flag.
    /// </summary>
    public int? MaxCacheLen { get; set; }

    /// <summary>
    /// How many chat completions may generate at the same time. Decoding is not
    /// free concurrency: each admitted request owns a KV cache and a native
    /// workspace, and the CPU kernels already use every core, so the default is
    /// one. Raise it only when the model is small enough that decode leaves
    /// cores idle.
    ///
    /// With <see cref="BatchChatCompletions"/> the gate is widened to at least
    /// <see cref="CompletionBatchSize"/>: those requests share one forward pass
    /// and the batcher's row count is the real bound.
    /// </summary>
    public int MaxConcurrentGenerations { get; set; } = 1;

    /// <summary>
    /// How many arrival requests may wait behind the concurrency cap. Beyond
    /// this the server answers 429 instead of parking the caller, so overload
    /// fails fast rather than becoming a timeout for everyone. Zero means
    /// "reject as soon as the cap is busy".
    /// </summary>
    public int MaxQueuedGenerations { get; set; } = 32;

    /// <summary>
    /// Budget in MB for the cross-request KV prefix cache: 0 disables it. A chat
    /// request restates its whole history, so this keeps a finished request's KV
    /// and hands it to the next request whose history extends it. Budgeted in
    /// bytes of KV rather than entries, because one long conversation can dwarf a
    /// hundred short ones.
    /// </summary>
    public int PrefixCacheMB { get; set; }

    /// <summary>
    /// How many <c>/v1/completions</c> sequences one model decodes together.
    /// All requests for a model share a single batcher, so this is the width of
    /// that batch, not a per-request setting. The per-model KV cache budget is
    /// divided between the rows. 1 still works but gains nothing.
    /// </summary>
    public int CompletionBatchSize { get; set; } = 8;

    /// <summary>
    /// Run <c>/v1/chat/completions</c> through the same per-model batcher as
    /// completions. Concurrent chat requests then share forward passes instead
    /// of each owning a generator. The trade is per-session KV reuse: a batched
    /// session prefills its whole prompt every turn (no incremental cache, no
    /// cross-request prefix cache) because the batcher owns the rows.
    /// </summary>
    public bool BatchChatCompletions { get; set; } = true;

    /// <summary>
    /// KV-cache implementation for non-batched chat sessions. Defaults to the
    /// flat <see cref="HostedKvCache.Standard"/> cache. <see cref="HostedKvCache.Paged"/>
    /// measured faster and lighter on the SmolLM2 CPU test; quantized/Int8 need
    /// a quality guard before they are used for hosted traffic.
    /// Set via --kv-cache CLI flag.
    /// </summary>
    public HostedKvCache KvCache { get; set; } = HostedKvCache.Standard;

    /// <summary>
    /// Optional JSON file with the per-tier model catalog: models, limits,
    /// defaults, low/medium/max presets and TTS voices. When empty, the catalog
    /// endpoint returns no models. Set via --catalog CLI flag.
    /// </summary>
    public string? CatalogPath { get; set; }

    /// <summary>
    /// Optional bearer/API key. When set, the destructive operational
    /// endpoints (<c>POST /v1/shutdown</c>, <c>DELETE /v1/models/{model}</c>)
    /// require it (<c>Authorization: Bearer &lt;key&gt;</c> or
    /// <c>X-Api-Key: &lt;key&gt;</c>). Leave empty to keep them open.
    /// Set via --api-key CLI flag.
    /// </summary>
    public string ApiKey { get; set; } = "";

    /// <summary>
    /// Enable MTP (NextN) speculative drafting for chat and completion requests.
    /// Only models that carry an MTP head draft; everything else ignores it.
    /// Set via <c>--mtp</c>.
    /// </summary>
    public bool MtpDraft { get; set; }

    /// <summary>
    /// Longest MTP draft chain per verification forward, 1..8. Requires
    /// <see cref="MtpDraft"/>. Set via <c>--mtp-tokens</c>.
    /// </summary>
    public int MtpDraftTokens { get; set; } = 4;

    /// <summary>
    /// Maximum tokens guessed by prompt-lookup drafting for chat and completion
    /// requests: 0 disables it (the default), 1..<see cref="GenerationConfig.MaxPromptLookupDraft"/>
    /// enables it. Works on batched and non-batched requests; output is unchanged.
    /// Set via <c>--prompt-lookup</c> (6) or <c>--prompt-lookup-draft &lt;n&gt;</c>.
    /// </summary>
    public int PromptLookupDraft { get; set; }

    /// <summary>
    /// Resolves a request's <c>prompt_lookup</c>/<c>prompt_lookup_draft</c>
    /// overrides against this server default. Null request fields keep the server
    /// default; <c>prompt_lookup=false</c> disables for that request.
    /// </summary>
    public int ResolvePromptLookupDraft(bool? requestEnabled, int? requestDraft)
    {
        if (requestEnabled == false) return 0;
        if (requestDraft is { } draft)
            return draft <= 0 ? 0 : Math.Clamp(draft, 1, GenerationConfig.MaxPromptLookupDraft);

        int serverDefault = Math.Clamp(PromptLookupDraft, 0, GenerationConfig.MaxPromptLookupDraft);
        if (requestEnabled == true)
            return serverDefault > 0 ? serverDefault : 6;
        return serverDefault;
    }
}

/// <summary>
/// Extension methods for registering SharpMind server services.
/// </summary>
public static class SharpMindServerExtensions
{
    /// <summary>
    /// Register SharpMind server services (ModelManager, SessionFactory, protocol types).
    /// </summary>
    public static IServiceCollection AddSharpMindServer(
        this IServiceCollection services,
        Action<SharpMindServerOptions>? configure = null)
    {
        var options = new SharpMindServerOptions();
        configure?.Invoke(options);
        return services.AddSharpMindServer(options);
    }

    /// <summary>
    /// Register SharpMind server services with an existing options instance.
    /// </summary>
    public static IServiceCollection AddSharpMindServer(
        this IServiceCollection services,
        SharpMindServerOptions options)
    {
        services.AddSingleton(options);
        services.AddSingleton<ModelManager>();
        services.AddSingleton<ModelLeaseService>();
        services.AddSingleton<BatchService>();
        services.AddSingleton(_ => new PrefixCache(options.PrefixCacheMB * 1024L * 1024L));
        services.AddSingleton<SessionFactory>();
        // Hosted-inference availability contract. The null implementation keeps
        // every feature unavailable without throwing until a real scheduler is
        // registered; Studio can poll from day one. TryAdd lets a host override.
        // A configured catalog file adds models/settings/voices without making
        // any feature live.
        if (!string.IsNullOrWhiteSpace(options.CatalogPath))
        {
            var catalog = new FileFeatureCatalog(options.CatalogPath);
            services.TryAddSingleton<IFeatureService>(
                _ => new CatalogFeatureService(new NullFeatureService(), catalog));
        }
        else
        {
            services.TryAddSingleton<IFeatureService, NullFeatureService>();
        }
        // Batched chat bounds itself by the batcher's row count, so the admission
        // gate must be wide enough to let a full batch in at once. With chat
        // batching off this is the old per-request concurrency cap.
        int concurrency = options.BatchChatCompletions
            ? Math.Max(options.MaxConcurrentGenerations, options.CompletionBatchSize)
            : options.MaxConcurrentGenerations;
        services.AddSingleton(_ => new GenerationGate(
            concurrency, options.MaxQueuedGenerations));
        return services;
    }
}
